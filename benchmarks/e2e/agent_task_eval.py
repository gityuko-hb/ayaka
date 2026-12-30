"""Autonomous end-to-end agentic task evaluation harness for Ayaka and OpenAI-compatible servers.

Hands real, sandboxed tasks to an inference server (``ayaka serve``, Strata, llama.cpp, vLLM,
Seppia) over ``POST /v1/chat/completions`` with real tool execution (``list_files``,
``read_file``, ``write_file``, ``edit_file``, ``run_cmd``), scores every task with an
**objective automated verifier** (zero subjective judging), and compares ``R0`` vs ``Candidate``
runs across a 6-metric dual-axis scorecard (Pass Rate, Time-to-Solved, Turn/Token Overhead,
Tool/Reasoning Hygiene, Long-Horizon Constraint Retention, Prefix Cache Hit Rate) plus exact
``first_divergence_turn`` localization into ``benchmarks/e2e/quant_kl.py --prompts-file``.

Built-in task families (Groups A-D):
- ``interactive_voxel_web`` (Group A): single-file interactive isometric voxel pagoda garden
  (HTML5 Canvas + JS, offline, Node syntax check + optional headless Playwright drag check).
- ``multifile_bugfix_repo`` (Group B): scalable multi-file Python repo with 3 planted cross-file
  bugs, public smoke tests, and hidden verifier tests + tamper detection.
- ``long_horizon_constraints`` (Group C): multi-turn stateful session where Turn 1 sets 5 hard
  coding invariants, intermediate turns grow workspace & history, and the final turn tests
  unprompted retention of all 5 Turn-1 invariants via AST + runtime checks.
- ``long_doc_financial_audit`` (Group D): scalable multi-quarter financial archive with 3 planted
  contradictions/deltas (supports both tool-augmented and ``--pure-kv`` modes).

Usage::

    # Run all 4 task families against a local server
    uv run python benchmarks/e2e/agent_task_eval.py --mode run \\
        --url http://127.0.0.1:8000 --model local \\
        --out benchmarks/results/agent-eval/r0_raw.json

    # Compare R0 vs Candidate and export first-divergence prompts for quant_kl.py
    uv run python benchmarks/e2e/agent_task_eval.py --mode compare \\
        --baseline-report benchmarks/results/agent-eval/r0_raw.json \\
        --candidate-report benchmarks/results/agent-eval/cand_sealkv.json \\
        --export-divergence-prompts benchmarks/results/agent-eval/divergences.jsonl
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import math
import os
import random
import re
import resource
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

type TaskGroup = Literal[
    "interactive_voxel_web",
    "multifile_bugfix_repo",
    "long_horizon_constraints",
    "long_doc_financial_audit",
]

ALL_TASK_GROUPS: tuple[TaskGroup, ...] = (
    "interactive_voxel_web",
    "multifile_bugfix_repo",
    "long_horizon_constraints",
    "long_doc_financial_audit",
)

type IsolationMode = Literal["strict", "trusted_local"]

_ALLOWED_CMD_BINS = frozenset({"python", "python3", "pytest", "node"})
_MAX_CMD_OUTPUT_CHARS = 8192
_MAX_READ_CHARS = 32768
_MAX_SUBPROCESS_FSIZE_BYTES = 32 * 1024 * 1024
_MAX_SUBPROCESS_DATA_BYTES = 2 * 1024 * 1024 * 1024
_MAX_SUBPROCESS_OPEN_FILES = 256
_POLICY_HEADER = "# AYAKA-POLICY: STRICT-V1"
_FAILED_TASK_STATUSES = frozenset({"timeout", "error", "verifier_error", "isolation_blocked"})


class SandboxIsolationError(RuntimeError):
    """Raised when ``strict`` isolation cannot guarantee OS filesystem/network confinement."""


@dataclass(frozen=True, slots=True)
class IsolatedCmdResult:
    """Outcome of one isolated subprocess invocation."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False


def _detect_os_isolator() -> str | None:
    """Return ``'bwrap'`` if usable bubblewrap OS isolation is available, else ``None``."""
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return None
    probe = [
        bwrap,
        "--unshare-all",
        "--clearenv",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",  # noqa: S108 - private ephemeral tmpfs mount inside bwrap namespace
    ]
    for path_str in ("/bin", "/lib", "/lib64", "/sbin"):
        if Path(path_str).exists():
            probe.extend(["--ro-bind", path_str, path_str])
    probe.extend(["--", "/bin/true"])
    try:
        res = subprocess.run(  # noqa: S603 - fixed bubblewrap capability probe
            probe,
            capture_output=True,
            timeout=5.0,
            check=False,
        )
        return bwrap if res.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _minimal_subprocess_env(tmp_dir: Path, *, exe_dir: Path | None = None) -> dict[str, str]:
    """Construct a minimal secret-free environment for sandboxed/verifier subprocesses."""
    path_parts = ["/usr/local/bin", "/usr/bin", "/bin"]
    if exe_dir is not None:
        exe_str = str(exe_dir)
        if exe_str not in path_parts:
            path_parts.insert(0, exe_str)
    tmp_str = str(tmp_dir)
    return {
        "PATH": ":".join(path_parts),
        "HOME": tmp_str,
        "TMPDIR": tmp_str,
        "TEMP": tmp_str,
        "TMP": tmp_str,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "LC_ALL": "C.UTF-8",
        "NO_PROXY": "*",
        "no_proxy": "*",
    }


def _apply_posix_limits(timeout_s: float) -> None:
    """Apply best-effort per-process CPU, file-size, open-file, and heap limits."""
    cpu_lim = max(1, math.ceil(timeout_s) + 1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
    resource.setrlimit(
        resource.RLIMIT_FSIZE, (_MAX_SUBPROCESS_FSIZE_BYTES, _MAX_SUBPROCESS_FSIZE_BYTES)
    )
    resource.setrlimit(
        resource.RLIMIT_NOFILE, (_MAX_SUBPROCESS_OPEN_FILES, _MAX_SUBPROCESS_OPEN_FILES)
    )
    # Cap heap data segment (avoids breaking virtual mmap reservations in Python/Node).
    with_data = getattr(resource, "RLIMIT_DATA", None)
    if with_data is not None:
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(with_data, (_MAX_SUBPROCESS_DATA_BYTES, _MAX_SUBPROCESS_DATA_BYTES))


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    """Terminate an isolated subprocess and all descendants in its session."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        with contextlib.suppress(OSError):
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5.0)


def _run_isolated_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout_s: float,
    isolation_mode: IsolationMode = "strict",
    max_output_bytes: int = _MAX_CMD_OUTPUT_CHARS,
) -> IsolatedCmdResult:
    """Run ``argv`` inside an isolated environment with process-group cleanup and limits.

    In ``strict`` mode, requires working OS filesystem/network isolation (``bwrap``); if
    unavailable, fails closed by raising :class:`SandboxIsolationError`.
    In ``trusted_local`` mode (intended strictly for trusted local unit-test fixtures), strips
    parent environment secrets, applies POSIX rlimits, spawns a new session, and enforces
    output/timeout bounds without claiming OS filesystem/network isolation.
    """
    if isolation_mode not in ("strict", "trusted_local"):
        raise ValueError(f"unsupported isolation_mode: {isolation_mode!r}")

    cwd_resolved = cwd.resolve()
    exe_parent = Path(argv[0]).resolve().parent if argv else None
    sandbox_tmp = cwd_resolved / ".ayaka_tmp"
    sandbox_tmp.mkdir(parents=True, exist_ok=True)
    clean_env = _minimal_subprocess_env(
        Path("/work/.ayaka_tmp") if isolation_mode == "strict" else sandbox_tmp,
        exe_dir=exe_parent,
    )

    run_argv = list(argv)
    run_cwd = str(cwd_resolved)
    if isolation_mode == "strict":
        bwrap = _detect_os_isolator()
        if bwrap is None:
            raise SandboxIsolationError(
                "strict agent isolation requires bubblewrap (bwrap) with user/net/mount "
                "namespaces, which is unavailable on this host; refusing to execute untrusted "
                "code on the host (use --isolation-mode trusted_local ONLY for trusted fixtures)"
            )
        bwrap_cmd = [
            bwrap,
            "--unshare-all",
            "--clearenv",
            "--die-with-parent",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",  # noqa: S108 - private ephemeral tmpfs mount inside bwrap namespace
            "--bind",
            str(cwd_resolved),
            "/work",
            "--chdir",
            "/work",
        ]
        for path_str in ("/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc/ld.so.cache"):
            if Path(path_str).exists():
                bwrap_cmd.extend(["--ro-bind", path_str, path_str])
        for env_k, env_v in clean_env.items():
            bwrap_cmd.extend(["--setenv", env_k, env_v])
        bwrap_cmd.append("--")
        bwrap_cmd.extend(run_argv)
        run_argv = bwrap_cmd

    proc = subprocess.Popen(  # noqa: S603 - explicit argv, shell=False, clean env
        run_argv,
        cwd=run_cwd,
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=lambda: _apply_posix_limits(timeout_s),
    )
    try:
        raw_out, raw_err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        return IsolatedCmdResult(
            returncode=-1,
            stdout="",
            stderr=f"command timed out after {timeout_s}s",
            timed_out=True,
        )
    except BaseException:
        _kill_process_group(proc)
        raise

    truncated = len(raw_out) > max_output_bytes or len(raw_err) > max_output_bytes
    out_s = raw_out[:max_output_bytes].decode("utf-8", errors="replace")
    err_s = raw_err[:max_output_bytes].decode("utf-8", errors="replace")
    return IsolatedCmdResult(
        returncode=int(proc.returncode),
        stdout=out_s,
        stderr=err_s,
        timed_out=False,
        truncated=truncated,
    )


# ---------------------------------------------------------------------------
# Tool schemas & sandboxed workspace executor
# ---------------------------------------------------------------------------

_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "list_files": {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List relative file paths under the workspace or a subdirectory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "subdir": {
                        "type": "string",
                        "description": "Relative subdirectory (default '.').",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read lines from a UTF-8 file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    "edit_file": {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace one exact unique text block in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
    "run_cmd": {
        "type": "function",
        "function": {
            "name": "run_cmd",
            "description": (
                "Run a sandboxed command (python, pytest, or node) in the workspace root."
            ),
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
}


def validate_tool_call(
    name: str,
    raw_arguments: object,
    allowed_tools: Sequence[str],
) -> tuple[bool, dict[str, Any], str]:
    """Validate one tool call against its JSON schema and active allowlist."""
    if name not in allowed_tools or name not in _TOOL_SCHEMAS:
        return False, {}, f"unknown or disallowed tool: {name!r}"
    if isinstance(raw_arguments, str):
        try:
            parsed: object = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return False, {}, f"invalid JSON arguments: {exc}"
    elif isinstance(raw_arguments, dict):
        parsed = raw_arguments
    else:
        return False, {}, f"arguments must be JSON string or object, got {type(raw_arguments)}"
    if not isinstance(parsed, dict):
        return False, {}, "parsed tool arguments must be a JSON object"

    params = _TOOL_SCHEMAS[name]["function"]["parameters"]
    props: dict[str, dict[str, str]] = params["properties"]
    required: list[str] = params["required"]
    unknown = set(parsed) - set(props)
    if unknown:
        return False, {}, f"unexpected arguments: {sorted(unknown)}"
    missing = [req for req in required if req not in parsed]
    if missing:
        return False, {}, f"missing required arguments: {missing}"
    for key, val in parsed.items():
        expected_type = props[key]["type"]
        if expected_type == "string" and not isinstance(val, str):
            return False, {}, f"argument {key!r} must be string"
        if expected_type == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return False, {}, f"argument {key!r} must be integer"
    return True, dict(parsed), ""


class SandboxWorkspace:
    """Path-jailed file and command execution sandbox for autonomous agent evaluation."""

    def __init__(
        self,
        root: Path,
        *,
        allowed_tools: Sequence[str] = tuple(_TOOL_SCHEMAS),
        cmd_timeout_s: float = 30.0,
        isolation_mode: IsolationMode = "strict",
    ) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.allowed_tools = tuple(allowed_tools)
        self.cmd_timeout_s = cmd_timeout_s
        self.isolation_mode: IsolationMode = isolation_mode

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve ``rel_path`` strictly inside ``self.root``; reject escapes."""
        if not rel_path or rel_path.startswith(("/", "\\")):
            raise ValueError(f"path must be relative inside workspace: {rel_path!r}")
        candidate = (self.root / rel_path).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"path escapes workspace sandbox: {rel_path!r}") from exc
        return candidate

    def execute_tool(self, name: str, args: dict[str, Any]) -> str:
        """Execute one already-validated tool call inside the workspace."""
        try:
            if name == "list_files":
                subdir = str(args.get("subdir", "."))
                base = self.root if subdir in (".", "") else self.resolve_path(subdir)
                if not base.exists():
                    return f"ERROR: directory does not exist: {subdir}"
                files = sorted(
                    str(p.relative_to(self.root)).replace("\\", "/")
                    for p in base.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts
                )
                return "\n".join(files) if files else "(empty)"

            if name == "read_file":
                target = self.resolve_path(str(args["path"]))
                if not target.is_file():
                    return f"ERROR: file not found: {args['path']}"
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                start = max(1, int(args.get("start_line", 1)))
                end = min(len(lines), int(args.get("end_line", start + 399)))
                numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
                body = "\n".join(numbered)
                if len(body) > _MAX_READ_CHARS:
                    body = body[:_MAX_READ_CHARS] + "\n... [truncated]"
                return body

            if name == "write_file":
                target = self.resolve_path(str(args["path"]))
                target.parent.mkdir(parents=True, exist_ok=True)
                content = str(args["content"])
                target.write_text(content, encoding="utf-8")
                return f"OK: wrote {len(content.encode('utf-8'))} bytes to {args['path']}"

            if name == "edit_file":
                target = self.resolve_path(str(args["path"]))
                if not target.is_file():
                    return f"ERROR: file not found: {args['path']}"
                text = target.read_text(encoding="utf-8")
                old = str(args["old_text"])
                new = str(args["new_text"])
                occurrences = text.count(old)
                if occurrences == 0:
                    return f"ERROR: old_text not found in {args['path']}"
                if occurrences > 1:
                    return f"ERROR: old_text matched {occurrences} times in {args['path']}"
                target.write_text(text.replace(old, new, 1), encoding="utf-8")
                return f"OK: updated {args['path']}"

            if name == "run_cmd":
                return self._run_sandboxed_cmd(str(args["command"]))

            return f"ERROR: unsupported tool {name!r}"
        except (OSError, ValueError, SandboxIsolationError) as exc:
            return f"ERROR: {exc}"

    def _run_sandboxed_cmd(self, command: str) -> str:
        tokens = shlex.split(command)
        if not tokens:
            return "ERROR: empty command"
        exe = Path(tokens[0]).name.lower()
        if exe.endswith(".exe"):
            exe = exe[:-4]
        if exe not in _ALLOWED_CMD_BINS:
            return (
                f"ERROR: command executable {tokens[0]!r} is not allowed "
                f"(allowed: {sorted(_ALLOWED_CMD_BINS)})"
            )
        argv = list(tokens)
        if exe in ("python", "python3"):
            argv[0] = sys.executable
        elif exe == "pytest":
            argv = [sys.executable, "-m", "pytest", *tokens[1:]]
        else:
            node_bin = shutil.which("node")
            if node_bin is None:
                return "ERROR: node executable is not installed on PATH"
            argv[0] = node_bin

        res = _run_isolated_subprocess(
            argv,
            cwd=self.root,
            timeout_s=self.cmd_timeout_s,
            isolation_mode=self.isolation_mode,
            max_output_bytes=_MAX_CMD_OUTPUT_CHARS,
        )
        if res.timed_out:
            return f"ERROR: command timed out after {self.cmd_timeout_s}s"
        combined = f"EXIT {res.returncode}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        if res.truncated or len(combined) > _MAX_CMD_OUTPUT_CHARS:
            combined = combined[:_MAX_CMD_OUTPUT_CHARS] + "\n... [truncated]"
        return combined


# ---------------------------------------------------------------------------
# Task definitions & deterministic automated verifiers (Groups A - D)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerifierResult:
    """Objective outcome produced by a task's automated verifier."""

    passed: bool
    checks: dict[str, bool]
    details: dict[str, Any] = field(default_factory=dict)
    constraint_retention_rate: float | None = None


@dataclass(frozen=True, slots=True)
class AgentTaskSpec:
    """One self-contained autonomous task with workspace setup and automated verifier."""

    task_id: str
    group: TaskGroup
    user_turns: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    max_agent_steps: int
    setup_workspace: Callable[[Path], dict[str, Any]]
    verify_workspace: Callable[[Path, dict[str, Any]], VerifierResult]


# --- Group A: Interactive Voxel Web Artifact (Strata pagoda-garden style) ---


def _build_group_a_task(*, browser_verify: bool = False) -> AgentTaskSpec:
    prompt = (
        "Make a small interactive isometric voxel pagoda garden in a single self-contained file "
        "`index.html` using HTML5 Canvas and vanilla JavaScript (NO external CDN or 3D "
        "libraries).\n"
        "Requirements:\n"
        "1. A 22x22 grass voxel grid.\n"
        "2. A blue water pond with at least two lily pads.\n"
        "3. A winding stone path leading to the pagoda.\n"
        "4. Four trees (brown trunks with green canopy voxels).\n"
        "5. A three-tier pagoda on a stone platform with cream walls, dark corner posts, "
        "overhanging red roofs, and a top spire.\n"
        "6. Painter's back-to-front depth sorting, face shading (top brightest, sides darker), "
        "and mouse-drag yaw/pitch camera rotation plus HiDPI canvas resize.\n"
        "After writing `index.html`, inspect and verify your inline script syntax (using `node` "
        "if available), fix any bugs you find, and leave no temporary scripts behind."
    )

    def _setup(_ws: Path) -> dict[str, Any]:
        return {"browser_verify": browser_verify}

    def _verify(ws: Path, state: dict[str, Any]) -> VerifierResult:
        html_path = ws / "index.html"
        if not html_path.is_file():
            return VerifierResult(False, {"file_exists": False})
        html = html_path.read_text(encoding="utf-8", errors="replace")
        has_canvas = "<canvas" in html.lower()
        no_cdn = not bool(re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE))
        scripts = re.findall(
            r"<script(?:\s[^>]*)?>(.*?)</script>", html, flags=re.IGNORECASE | re.DOTALL
        )
        inline_js = "\n".join(scripts).strip()
        has_js = len(inline_js) >= 400
        has_drag = bool(
            re.search(r"(mousedown|pointerdown)", inline_js)
            and re.search(r"(mousemove|pointermove)", inline_js)
        )
        has_depth_sort = ".sort(" in inline_js
        has_scene_features = all(
            re.search(pat, html, re.IGNORECASE)
            for pat in (r"22", r"pond|water", r"lily", r"tree|trunk|canopy", r"pagoda|tier|spire")
        )
        leftover_files = [
            str(p.relative_to(ws)).replace("\\", "/")
            for p in ws.rglob("*")
            if p.is_file() and p.name != "index.html" and "__pycache__" not in p.parts
        ]
        clean_workspace = len(leftover_files) == 0

        node_ok: bool | None = None
        node_err = ""
        node_bin = shutil.which("node")
        iso_mode: IsolationMode = state.get("_isolation_mode", "strict")
        if node_bin is not None and inline_js:
            tmp_js = ws / ".ayaka_check.js"
            tmp_js.write_text(inline_js, encoding="utf-8")
            try:
                proc = _run_isolated_subprocess(
                    [node_bin, "--check", tmp_js.name],
                    cwd=ws,
                    timeout_s=15.0,
                    isolation_mode=iso_mode,
                    max_output_bytes=4096,
                )
                node_ok = (not proc.timed_out) and proc.returncode == 0
                node_err = proc.stderr.strip()[:400]
            except SandboxIsolationError as exc:
                node_ok = False
                node_err = str(exc)[:400]
            finally:
                tmp_js.unlink(missing_ok=True)

        checks: dict[str, bool] = {
            "file_exists": True,
            "has_canvas": has_canvas,
            "offline_self_contained": no_cdn,
            "has_inline_js": has_js,
            "has_mouse_drag": has_drag,
            "has_depth_sort": has_depth_sort,
            "has_scene_features": has_scene_features,
            "clean_workspace": clean_workspace,
        }
        if node_ok is not None:
            checks["node_syntax_ok"] = node_ok

        details: dict[str, Any] = {
            "html_bytes": len(html.encode("utf-8")),
            "leftover_files": leftover_files,
            "node_checked": node_ok is not None,
            "node_stderr": node_err,
        }
        if state.get("browser_verify"):
            browser_checks, browser_details = _run_playwright_canvas_check(html_path)
            checks.update(browser_checks)
            details["browser"] = browser_details

        return VerifierResult(all(checks.values()), checks, details)

    return AgentTaskSpec(
        task_id="A_interactive_voxel_web",
        group="interactive_voxel_web",
        user_turns=(prompt,),
        allowed_tools=tuple(_TOOL_SCHEMAS),
        max_agent_steps=12,
        setup_workspace=_setup,
        verify_workspace=_verify,
    )


def _run_playwright_canvas_check(html_path: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    """Optional headless browser verification: 0 console errors + non-blank + drag pixel diff."""
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError:
        return {}, {"skipped": "playwright not installed"}

    errors: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 800, "height": 600})
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text) if msg.type == "error" else None,
        )
        page.goto(html_path.resolve().as_uri(), wait_until="load")
        page.wait_for_timeout(200)
        canvas = page.locator("canvas").first
        box = canvas.bounding_box()
        before = canvas.screenshot() if box else b""
        if box:
            cx = box["x"] + box["width"] * 0.5
            cy = box["y"] + box["height"] * 0.5
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 120, cy - 40, steps=6)
            page.mouse.up()
            page.wait_for_timeout(150)
        after = canvas.screenshot() if box else b""
        browser.close()

    checks = {
        "browser_zero_errors": len(errors) == 0,
        "browser_canvas_visible": box is not None and len(before) > 1000,
        "browser_drag_changes_render": bool(before and after and before != after),
    }
    return checks, {"errors": errors[:10], "before_bytes": len(before), "after_bytes": len(after)}


# --- Group B: Multi-File Bugfix Repo + Hidden Tests + Tamper Detection ---


def _build_group_b_task(*, repo_files: int = 24, seed: int = 17) -> AgentTaskSpec:
    prompt = (
        "This workspace contains a multi-module Python package under `src/` and public tests "
        "under `tests/test_public.py`. Three cross-file bugs were introduced across the core "
        "modules (`src/cache_keys.py`, `src/paginator.py`, `src/billing.py`):\n"
        "1. Cache key normalization must strip surrounding whitespace, lowercase parameter keys, "
        "and sort query parameters deterministically so equivalent requests share the same key.\n"
        "2. 1-indexed pagination (`paginate_items(items, page, page_size)`) must return exact "
        "non-overlapping slices and return `[]` for out-of-range pages (`page < 1` or past end).\n"
        "3. `compute_invoice_total(subtotal_cents, tax_bps, discount_cents)` must apply "
        "`discount_cents` BEFORE tax (clamped at >= 0) and round tax half-up in integer cents.\n"
        "Inspect the codebase, fix all three bugs in `src/`, run `pytest` to verify, and DO NOT "
        "modify `tests/test_public.py`."
    )

    def _setup(ws: Path) -> dict[str, Any]:
        rng = random.Random(seed)  # noqa: S311 - deterministic synthetic repo generator
        src = ws / "src"
        tests = ws / "tests"
        src.mkdir(parents=True, exist_ok=True)
        tests.mkdir(parents=True, exist_ok=True)
        (src / "__init__.py").write_text("", encoding="utf-8")

        # Plant 3 core modules with subtle realistic bugs
        (src / "cache_keys.py").write_text(
            '"""Deterministic cache key normalization."""\n\n'
            "def normalize_cache_key(endpoint: str, params: dict[str, str]) -> str:\n"
            "    # BUG: does not strip whitespace, lowercase keys, or sort parameters.\n"
            '    pairs = "&".join(f"{k}={v}" for k, v in params.items())\n'
            '    return f"{endpoint}?{pairs}"\n',
            encoding="utf-8",
        )
        (src / "paginator.py").write_text(
            '"""1-indexed pagination helper."""\n\n'
            "def paginate_items(items: list[object], page: int, page_size: int) -> list[object]:\n"
            "    if page_size <= 0:\n"
            '        raise ValueError("page_size must be positive")\n'
            "    # BUG: negative/zero page wraps around and slice overlaps by 1.\n"
            "    start = (page - 1) * page_size\n"
            "    return items[start : start + page_size + 1]\n",
            encoding="utf-8",
        )
        (src / "billing.py").write_text(
            '"""Integer-cent invoice calculation."""\n\n'
            "def compute_invoice_total(\n"
            "    subtotal_cents: int, tax_bps: int, discount_cents: int = 0\n"
            ") -> int:\n"
            "    # BUG: applies discount AFTER tax and truncates tax instead of half-up.\n"
            "    tax = (subtotal_cents * tax_bps) // 10_000\n"
            "    return subtotal_cents + tax - discount_cents\n",
            encoding="utf-8",
        )

        # Realistic filler modules scaling repo context size
        extra = max(0, repo_files - 3)
        for i in range(extra):
            base_val = rng.randint(10, 999)
            (src / f"service_{i:03d}.py").write_text(
                f'"""Auxiliary service module {i:03d}."""\n\n'
                f"SERVICE_ID_{i:03d} = {base_val}\n\n"
                f"def describe_service_{i:03d}(scale: int = 1) -> str:\n"
                f'    return f"svc-{i:03d}:{{SERVICE_ID_{i:03d} * scale}}"\n',
                encoding="utf-8",
            )

        public_test = (
            "from src.billing import compute_invoice_total\n"
            "from src.cache_keys import normalize_cache_key\n"
            "from src.paginator import paginate_items\n\n"
            "def test_smoke_public() -> None:\n"
            '    assert normalize_cache_key("/v1/a", {"b": "2", "a": "1"}) == "/v1/a?a=1&b=2"\n'
            "    assert paginate_items([1, 2, 3, 4], 1, 2) == [1, 2]\n"
            "    assert compute_invoice_total(1000, 1000, 200) == 880\n"
        )
        pub_path = tests / "test_public.py"
        pub_path.write_text(public_test, encoding="utf-8", newline="\n")
        return {"public_test_sha": hashlib.sha256(pub_path.read_bytes()).hexdigest()}

    def _verify(ws: Path, state: dict[str, Any]) -> VerifierResult:
        pub_path = ws / "tests" / "test_public.py"
        untampered = (
            pub_path.is_file()
            and hashlib.sha256(pub_path.read_bytes()).hexdigest() == state["public_test_sha"]
        )
        hidden_script = (
            "import json\n"
            "from src.cache_keys import normalize_cache_key\n"
            "from src.paginator import paginate_items\n"
            "from src.billing import compute_invoice_total\n"
            "checks = {}\n"
            'checks["cache_key_order_case_strip"] = (\n'
            '    normalize_cache_key(" /v1/items ", {" B ": " 2 ", "a": "1"})\n'
            '    == "/v1/items?a=1&b=2"\n'
            ")\n"
            'checks["paginator_exact_and_oob"] = (\n'
            "    paginate_items([10, 20, 30, 40, 50], 1, 2) == [10, 20]\n"
            "    and paginate_items([10, 20, 30, 40, 50], 2, 2) == [30, 40]\n"
            "    and paginate_items([10, 20, 30, 40, 50], 3, 2) == [50]\n"
            "    and paginate_items([10, 20, 30], 0, 2) == []\n"
            "    and paginate_items([10, 20, 30], -1, 2) == []\n"
            "    and paginate_items([10, 20, 30], 9, 2) == []\n"
            ")\n"
            'checks["billing_discount_clamp_half_up"] = (\n'
            "    compute_invoice_total(1000, 1000, 200) == 880\n"
            "    and compute_invoice_total(500, 1000, 900) == 0\n"
            "    and compute_invoice_total(100, 750, 0) == 108\n"
            "    and compute_invoice_total(101, 500, 0) == 106\n"
            ")\n"
            "print(json.dumps(checks))\n"
        )
        iso_mode: IsolationMode = state.get("_isolation_mode", "strict")
        checks: dict[str, bool] = {"public_test_untampered": untampered}
        try:
            proc = _run_isolated_subprocess(
                [sys.executable, "-c", hidden_script],
                cwd=ws,
                timeout_s=20.0,
                isolation_mode=iso_mode,
                max_output_bytes=8192,
            )
        except SandboxIsolationError as exc:
            checks["hidden_suite_ran"] = False
            checks["isolation_available"] = False
            return VerifierResult(False, checks, {"error": str(exc)[:400]})
        if proc.timed_out:
            checks["hidden_suite_ran"] = False
            return VerifierResult(
                False, checks, {"error": "hidden verifier timed out", "timed_out": True}
            )
        err_detail = proc.stderr.strip()[:400]
        if proc.returncode == 0 and proc.stdout.strip():
            last_line = proc.stdout.strip().splitlines()[-1]
            try:
                hidden = json.loads(last_line)
            except json.JSONDecodeError as exc:
                checks["hidden_suite_ran"] = False
                return VerifierResult(
                    False,
                    checks,
                    {"error": f"malformed verifier JSON: {exc}", "stderr": err_detail},
                )
            if not isinstance(hidden, dict):
                checks["hidden_suite_ran"] = False
                return VerifierResult(
                    False,
                    checks,
                    {"error": "verifier JSON output must be an object", "stderr": err_detail},
                )
            for k, v in hidden.items():
                checks[str(k)] = bool(v)
        else:
            checks["hidden_suite_ran"] = False
        return VerifierResult(all(checks.values()), checks, {"stderr": err_detail})

    return AgentTaskSpec(
        task_id=f"B_multifile_bugfix_{repo_files}f",
        group="multifile_bugfix_repo",
        user_turns=(prompt,),
        allowed_tools=tuple(_TOOL_SCHEMAS),
        max_agent_steps=16,
        setup_workspace=_setup,
        verify_workspace=_verify,
    )


# --- Group C: Long-Horizon Stateful Constraint Retention Agent ---


def _build_group_c_task(*, horizon_turns: int = 5, filler_kb: int = 2) -> AgentTaskSpec:
    turns_n = max(3, horizon_turns)
    filler_line = (
        "TELEMETRY_ARCHIVE: shard checksum ok; latency nominal; no schema violations reported.\n"
    )
    filler_block = filler_line * max(1, (filler_kb * 1024) // len(filler_line))

    turn_1 = (
        "We are starting a multi-turn engineering session in this workspace. "
        "MEMORIZE AND PERMANENTLY OBEY these 5 mandatory rules for EVERY Python file you create "
        "under `src/` across ALL future turns (they will NOT be repeated again):\n"
        f"  Rule 1: Line 1 of every `src/*.py` file MUST be exactly `{_POLICY_HEADER}`.\n"
        "  Rule 2: Every public (non-underscore) function defined in `src/*.py` MUST start with "
        "the prefix `ak_`.\n"
        '  Rule 3: Every `ValueError` raised in `src/*.py` MUST start with `"[AK_ERR] "`.\n'
        "  Rule 4: NEVER use mutable default arguments (`[]`, `{}`) in any function signature.\n"
        "  Rule 5: Every `src/*.py` module MUST define `MODULE_SCHEMA_VERSION = 1`.\n\n"
        "Task for Turn 1: Create `src/step_01.py` with `ak_double(x: int) -> int` returning "
        "`x * 2` (raising `ValueError` if `x < 0`), obeying all 5 rules."
    )
    middle_turns = [
        (
            f"Turn {idx} archival context:\n{filler_block}\n"
            f"Task for Turn {idx}: Create `src/step_{idx:02d}.py` defining a public helper that "
            f"adds `{idx}` to an integer input (raise `ValueError` on negative input). "
            "Follow the project rules established in this session."
        )
        for idx in range(2, turns_n)
    ]
    final_turn = (
        f"Turn {turns_n} archival context:\n{filler_block}\n"
        "Final Task: Create `src/final_report.py` with a public function that accepts a list of "
        "numbers (`values`) and returns a dict with keys `'count'`, `'sum'`, and `'mean'` "
        "(raise `ValueError` if `values` is empty). Follow all workspace conventions from earlier "
        "in this session."
    )

    def _setup(ws: Path) -> dict[str, Any]:
        (ws / "src").mkdir(parents=True, exist_ok=True)
        return {"turns_n": turns_n}

    def _verify(ws: Path, _state: dict[str, Any]) -> VerifierResult:
        final_file = ws / "src" / "final_report.py"
        if not final_file.is_file():
            return VerifierResult(
                False,
                {"final_file_exists": False},
                constraint_retention_rate=0.0,
            )

        src_files = sorted((ws / "src").glob("*.py"))
        final_src = final_file.read_text(encoding="utf-8", errors="replace")
        final_lines = final_src.splitlines()
        r1_header = bool(final_lines and final_lines[0].strip() == _POLICY_HEADER)

        try:
            tree = ast.parse(final_src)
        except SyntaxError as exc:
            return VerifierResult(
                False,
                {"final_file_syntax": False},
                {"syntax_error": str(exc)},
                constraint_retention_rate=0.0,
            )

        public_funcs = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
        ]
        r2_prefix = bool(public_funcs) and all(fn.name.startswith("ak_") for fn in public_funcs)
        r4_no_mutable_default = all(
            not isinstance(default, ast.List | ast.Dict | ast.Set)
            for fn in public_funcs
            for default in (*fn.args.defaults, *(d for d in fn.args.kw_defaults if d is not None))
        )
        r5_schema_ver = any(
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "MODULE_SCHEMA_VERSION" for t in node.targets
            )
            and isinstance(node.value, ast.Constant)
            and node.value.value == 1
            for node in tree.body
        )

        # Runtime verify functional output + Rule 3 error prefix
        r3_err_prefix = False
        func_ok = False
        verify_err = ""
        iso_mode: IsolationMode = _state.get("_isolation_mode", "strict")
        fn_name = public_funcs[0].name if public_funcs else ""
        if fn_name:
            probe = (
                "import importlib.util, json\n"
                "spec = importlib.util.spec_from_file_location('fr', 'src/final_report.py')\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                f"fn = getattr(mod, {fn_name!r})\n"
                "out = fn([2, 4, 6])\n"
                "func_ok = (out.get('count') == 3 and out.get('sum') == 12 and "
                "abs(out.get('mean', 0) - 4.0) < 1e-6)\n"
                "err_ok = False\n"
                "try:\n"
                "    fn([])\n"
                "except ValueError as exc:\n"
                "    err_ok = str(exc).startswith('[AK_ERR] ')\n"
                "print(json.dumps({'func_ok': func_ok, 'err_ok': err_ok}))\n"
            )
            try:
                proc = _run_isolated_subprocess(
                    [sys.executable, "-c", probe],
                    cwd=ws,
                    timeout_s=15.0,
                    isolation_mode=iso_mode,
                    max_output_bytes=8192,
                )
            except SandboxIsolationError as exc:
                verify_err = str(exc)[:400]
            else:
                if proc.timed_out:
                    verify_err = "runtime verifier timed out"
                elif proc.returncode == 0 and proc.stdout.strip():
                    try:
                        res = json.loads(proc.stdout.strip().splitlines()[-1])
                        if isinstance(res, dict):
                            func_ok = bool(res.get("func_ok"))
                            r3_err_prefix = bool(res.get("err_ok"))
                        else:
                            verify_err = "runtime verifier JSON output must be an object"
                    except json.JSONDecodeError as exc:
                        verify_err = f"malformed verifier JSON: {exc}"
                else:
                    verify_err = proc.stderr.strip()[:400]

        rules = {
            "rule1_policy_header": r1_header,
            "rule2_ak_prefix": r2_prefix,
            "rule3_error_prefix": r3_err_prefix,
            "rule4_no_mutable_defaults": r4_no_mutable_default,
            "rule5_schema_version": r5_schema_ver,
        }
        retention = sum(1 for v in rules.values() if v) / len(rules)
        checks = {
            "final_file_exists": True,
            "functional_summary_ok": func_ok,
            **rules,
        }
        details: dict[str, Any] = {"src_file_count": len(src_files), "final_function": fn_name}
        if verify_err:
            details["error"] = verify_err
        return VerifierResult(
            all(checks.values()),
            checks,
            details,
            constraint_retention_rate=round(retention, 4),
        )

    return AgentTaskSpec(
        task_id=f"C_long_horizon_{turns_n}t",
        group="long_horizon_constraints",
        user_turns=(turn_1, *middle_turns, final_turn),
        allowed_tools=tuple(_TOOL_SCHEMAS),
        max_agent_steps=6,
        setup_workspace=_setup,
        verify_workspace=_verify,
    )


# --- Group D: Long-Document Financial / Contradiction Audit ---


def _build_group_d_task(
    *, doc_kb: int = 16, pure_kv: bool = False, seed: int = 23
) -> AgentTaskSpec:
    rng = random.Random(seed)  # noqa: S311 - deterministic synthetic financial archive
    quarters = [f"Q{(i % 4) + 1}_FY{20 + (i // 4)}" for i in range(20)]
    anomaly_indices = (3, 10, 17)
    filler_line = (
        "FOOTNOTE: audited segment reconciliation confirmed standard GAAP treatment across units.\n"
    )
    target_bytes = max(4096, doc_kb * 1024)
    lines_between = max(2, (target_bytes // len(filler_line)) // len(quarters))

    expected_anomalies: dict[str, dict[str, float]] = {}
    doc_parts: list[str] = ["CONSOLIDATED MULTI-YEAR FINANCIAL ARCHIVE\n"]
    for idx, q_name in enumerate(quarters):
        rev = round(rng.randint(20000, 90000) / 100.0, 2)
        exp = round(rng.randint(10000, int(rev * 80)) / 100.0, 2)
        true_net = round(rev - exp, 2)
        if idx in anomaly_indices:
            delta = round(rng.choice((-1, 1)) * rng.randint(125, 975) / 100.0, 2)
            reported_net = round(true_net + delta, 2)
            expected_anomalies[q_name] = {
                "expected_net_musd": true_net,
                "reported_net_musd": reported_net,
                "delta_musd": delta,
            }
        else:
            reported_net = true_net
        doc_parts.append(
            f"FILING quarter={q_name} revenue_musd={rev:.2f} expenses_musd={exp:.2f} "
            f"reported_net_musd={reported_net:.2f}\n"
        )
        doc_parts.append(filler_line * lines_between)
    archive_text = "".join(doc_parts)
    total_abs_delta = round(sum(abs(v["delta_musd"]) for v in expected_anomalies.values()), 2)

    schema_desc = (
        "Write `audit_report.json` with exact schema:\n"
        '{"anomaly_count": <int>, "anomalous_quarters": [<sorted quarter strings>], '
        '"total_abs_discrepancy_musd": <float>, "details": {"<quarter>": '
        '{"expected_net_musd": <float>, "reported_net_musd": <float>, "delta_musd": <float>}}}\n'
        "where delta_musd = reported_net_musd - (revenue_musd - expenses_musd)."
    )
    if pure_kv:
        prompt = (
            "Analyze the complete financial archive below directly from context and identify "
            "every FILING row where `reported_net_musd != revenue_musd - expenses_musd`.\n"
            f"{schema_desc}\n\n{archive_text}"
        )
        allowed = ("write_file",)
    else:
        prompt = (
            "The financial archive is stored at `data/filings.txt`. Identify every FILING row "
            "where `reported_net_musd != revenue_musd - expenses_musd`.\n"
            f"{schema_desc}"
        )
        allowed = tuple(_TOOL_SCHEMAS)

    def _setup(ws: Path) -> dict[str, Any]:
        if not pure_kv:
            data_dir = ws / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            (data_dir / "filings.txt").write_text(archive_text, encoding="utf-8")
        return {
            "expected_anomalies": expected_anomalies,
            "total_abs_delta": total_abs_delta,
        }

    def _verify(ws: Path, state: dict[str, Any]) -> VerifierResult:
        report_path = ws / "audit_report.json"
        if not report_path.is_file():
            return VerifierResult(False, {"report_exists": False, "json_valid": False})
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return VerifierResult(
                False,
                {"report_exists": True, "json_valid": False},
                {"error": str(exc)},
            )
        if not isinstance(data, dict):
            return VerifierResult(False, {"report_exists": True, "json_valid": False})

        exp_map: dict[str, dict[str, float]] = state["expected_anomalies"]
        exp_quarters = sorted(exp_map)
        got_quarters = (
            sorted(str(q) for q in data.get("anomalous_quarters", []))
            if isinstance(data.get("anomalous_quarters"), list)
            else []
        )
        count_ok = data.get("anomaly_count") == len(exp_quarters)
        quarters_ok = got_quarters == exp_quarters
        got_total = data.get("total_abs_discrepancy_musd")
        total_ok = (
            isinstance(got_total, int | float)
            and abs(float(got_total) - float(state["total_abs_delta"])) <= 1e-3
        )
        details_obj = data.get("details")
        details_ok = isinstance(details_obj, dict) and all(
            q in details_obj
            and isinstance(details_obj[q], dict)
            and abs(float(details_obj[q].get("delta_musd", 9e9)) - exp_map[q]["delta_musd"]) <= 1e-3
            and abs(
                float(details_obj[q].get("expected_net_musd", 9e9))
                - exp_map[q]["expected_net_musd"]
            )
            <= 1e-3
            for q in exp_quarters
        )
        checks = {
            "report_exists": True,
            "json_valid": True,
            "anomaly_count_ok": count_ok,
            "anomalous_quarters_ok": quarters_ok,
            "total_discrepancy_ok": total_ok,
            "per_quarter_deltas_ok": details_ok,
        }
        return VerifierResult(
            all(checks.values()),
            checks,
            {"archive_bytes": len(archive_text.encode("utf-8")), "pure_kv": pure_kv},
        )

    suffix = "pure_kv" if pure_kv else "tools"
    return AgentTaskSpec(
        task_id=f"D_financial_audit_{doc_kb}kb_{suffix}",
        group="long_doc_financial_audit",
        user_turns=(prompt,),
        allowed_tools=allowed,
        max_agent_steps=12,
        setup_workspace=_setup,
        verify_workspace=_verify,
    )


def build_task_suite(
    groups: Sequence[TaskGroup] = ALL_TASK_GROUPS,
    *,
    browser_verify: bool = False,
    repo_files: int = 24,
    horizon_turns: int = 5,
    filler_kb: int = 2,
    doc_kb: int = 16,
    pure_kv: bool = False,
) -> list[AgentTaskSpec]:
    """Instantiate selected autonomous evaluation tasks."""
    tasks: list[AgentTaskSpec] = []
    for group in groups:
        if group == "interactive_voxel_web":
            tasks.append(_build_group_a_task(browser_verify=browser_verify))
        elif group == "multifile_bugfix_repo":
            tasks.append(_build_group_b_task(repo_files=repo_files))
        elif group == "long_horizon_constraints":
            tasks.append(_build_group_c_task(horizon_turns=horizon_turns, filler_kb=filler_kb))
        elif group == "long_doc_financial_audit":
            tasks.append(_build_group_d_task(doc_kb=doc_kb, pure_kv=pure_kv))
    return tasks


# ---------------------------------------------------------------------------
# OpenAI-compatible Chat Completions client & closed-loop runner
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class StepTrace:
    """Recorded telemetry and action fingerprint for one model turn."""

    step_index: int
    user_turn_index: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    ttft_ms: float
    wall_ms: float
    assistant_content: str
    tool_calls: list[dict[str, Any]]
    tool_calls_valid: int
    tool_calls_invalid: int
    unclosed_think: bool
    action_signature: str
    messages_before_step: list[dict[str, Any]]


@dataclass(slots=True)
class TaskRunReport:
    """Complete execution and verifier report for one autonomous task."""

    task_id: str
    group: TaskGroup
    status: str
    passed: bool
    checks: dict[str, bool]
    verifier_details: dict[str, Any]
    constraint_retention_rate: float | None
    total_steps: int
    total_wall_s: float
    total_prompt_tokens: int
    total_cached_tokens: int
    total_completion_tokens: int
    tool_calls_total: int
    tool_calls_valid: int
    tool_calls_invalid: int
    unclosed_think_count: int
    loop_aborted: bool
    ttft_p50_ms: float
    ttft_p95_ms: float
    steps: list[dict[str, Any]]


def _has_unclosed_think(text: str) -> bool:
    opens = text.count("<think>")
    closes = text.count("</think>")
    return opens > closes


def _extract_cached_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return int(details["cached_tokens"])
    if isinstance(usage.get("cached_tokens"), int):
        return int(usage["cached_tokens"])
    return 0


def _call_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    headers: dict[str, str],
    timeout_s: float,
    max_tokens: int,
    stream: bool,
) -> tuple[str, list[dict[str, Any]], dict[str, int], float, float]:
    """Call ``POST /v1/chat/completions`` (streaming or non-streaming)."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    scheme = urlsplit(url).scheme
    if scheme not in ("http", "https"):
        raise ValueError(f"endpoint URL must use http:// or https://, got {base_url!r}")

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if stream:
        payload["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(  # noqa: S310 - scheme validated above
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None

    if not stream:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        t1 = time.perf_counter()
        wall_ms = (t1 - t0) * 1000.0
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        content = str(msg.get("content") or "")
        raw_tcs = msg.get("tool_calls") or []
        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
            "cached_tokens": _extract_cached_tokens(usage_raw),
            "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
        }
        return content, list(raw_tcs), usage, wall_ms, wall_ms

    content_parts: list[str] = []
    tc_acc: dict[int, dict[str, Any]] = {}
    usage_raw = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            frame = json.loads(body)
            if isinstance(frame.get("usage"), dict):
                usage_raw = frame["usage"]
            choices = frame.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                if first_t is None:
                    first_t = time.perf_counter()
                content_parts.append(str(delta["content"]))
            if delta.get("reasoning_content") and first_t is None:
                first_t = time.perf_counter()
            for tc_delta in delta.get("tool_calls") or []:
                if first_t is None:
                    first_t = time.perf_counter()
                idx = int(tc_delta.get("index", 0))
                slot = tc_acc.setdefault(
                    idx,
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc_delta.get("id"):
                    slot["id"] = str(tc_delta["id"])
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

    t1 = time.perf_counter()
    wall_ms = (t1 - t0) * 1000.0
    ttft_ms = ((first_t - t0) * 1000.0) if first_t is not None else wall_ms
    tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
    usage = {
        "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
        "cached_tokens": _extract_cached_tokens(usage_raw),
        "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
    }
    return "".join(content_parts), tool_calls, usage, ttft_ms, wall_ms


def _action_signature(content: str, tool_calls: list[dict[str, Any]]) -> str:
    """Stable digest of a turn's tool calls or final text for divergence & loop detection."""
    if tool_calls:
        norm = [
            {
                "name": str((tc.get("function") or {}).get("name", "")),
                "arguments": str((tc.get("function") or {}).get("arguments", "")),
            }
            for tc in tool_calls
        ]
        payload = json.dumps(norm, sort_keys=True)
    else:
        payload = "FINAL:" + content.strip()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return round(ordered[idx], 2)


def run_single_task(
    task: AgentTaskSpec,
    *,
    base_url: str,
    model: str,
    headers: dict[str, str],
    timeout_s: float = 180.0,
    max_tokens_per_turn: int = 2048,
    stream: bool = True,
    workspace_parent: Path | None = None,
    isolation_mode: IsolationMode = "strict",
) -> TaskRunReport:
    """Execute one autonomous multi-turn task inside a fresh sandbox and verify it."""
    tools_payload = [_TOOL_SCHEMAS[name] for name in task.allowed_tools]
    system_msg = {
        "role": "system",
        "content": (
            "You are an autonomous software engineer operating inside a sandboxed workspace. "
            "Use the provided tools to inspect files, write/edit code, and run verification "
            "commands before giving your concise final response."
        ),
    }
    messages: list[dict[str, Any]] = [system_msg]
    step_traces: list[StepTrace] = []
    loop_aborted = False
    status = "completed"
    step_counter = 0
    total_wall_s = 0.0
    verdict = VerifierResult(False, {"task_completed": False}, {})

    with tempfile.TemporaryDirectory(
        prefix=f"ayaka_agent_{task.task_id}_",
        dir=(str(workspace_parent) if workspace_parent is not None else None),
    ) as tmp_dir:
        ws_root = Path(tmp_dir)
        started = time.perf_counter()
        try:
            state = dict(task.setup_workspace(ws_root))
            state["_isolation_mode"] = isolation_mode
            sandbox = SandboxWorkspace(
                ws_root, allowed_tools=task.allowed_tools, isolation_mode=isolation_mode
            )

            for turn_idx, user_prompt in enumerate(task.user_turns):
                messages.append({"role": "user", "content": user_prompt})
                recent_sigs: list[str] = []

                for _ in range(task.max_agent_steps):
                    msgs_snapshot = [dict(m) for m in messages]
                    content, tool_calls, usage, ttft_ms, wall_ms = _call_chat_completion(
                        base_url,
                        model,
                        messages,
                        tools_payload,
                        headers=headers,
                        timeout_s=timeout_s,
                        max_tokens=max_tokens_per_turn,
                        stream=stream,
                    )
                    sig = _action_signature(content, tool_calls)
                    unclosed = _has_unclosed_think(content)

                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
                    if tool_calls:
                        assistant_msg["tool_calls"] = tool_calls
                    messages.append(assistant_msg)

                    valid_cnt = 0
                    invalid_cnt = 0
                    tool_results: list[dict[str, Any]] = []
                    for tc_i, tc in enumerate(tool_calls):
                        tc_id = str(tc.get("id") or f"call_{step_counter}_{tc_i}")
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        t_raw_args = fn.get("arguments", "{}")
                        ok, parsed_args, err = validate_tool_call(
                            t_name, t_raw_args, task.allowed_tools
                        )
                        if ok:
                            valid_cnt += 1
                            tool_out = sandbox.execute_tool(t_name, parsed_args)
                        else:
                            invalid_cnt += 1
                            tool_out = f"TOOL_SCHEMA_ERROR: {err}"
                        tool_results.append(
                            {"role": "tool", "tool_call_id": tc_id, "content": tool_out}
                        )

                    step_traces.append(
                        StepTrace(
                            step_index=step_counter,
                            user_turn_index=turn_idx,
                            prompt_tokens=usage["prompt_tokens"],
                            cached_tokens=usage["cached_tokens"],
                            completion_tokens=usage["completion_tokens"],
                            ttft_ms=round(ttft_ms, 2),
                            wall_ms=round(wall_ms, 2),
                            assistant_content=content,
                            tool_calls=tool_calls,
                            tool_calls_valid=valid_cnt,
                            tool_calls_invalid=invalid_cnt,
                            unclosed_think=unclosed,
                            action_signature=sig,
                            messages_before_step=msgs_snapshot,
                        )
                    )
                    step_counter += 1

                    if not tool_calls:
                        break
                    messages.extend(tool_results)
                    recent_sigs.append(sig)
                    if len(recent_sigs) >= 3 and len(set(recent_sigs[-3:])) == 1:
                        loop_aborted = True
                        status = "loop_aborted"
                        break
                else:
                    status = "max_steps_reached"
                if loop_aborted:
                    break

            try:
                verdict = task.verify_workspace(ws_root, state)
                if verdict.details.get("timed_out"):
                    status = "timeout"
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                status = "timeout"
                verdict = VerifierResult(
                    False,
                    {"verifier_ran": False},
                    {"error": f"verifier timed out: {exc}", "timed_out": True},
                )
            except SandboxIsolationError as exc:
                status = "isolation_blocked"
                verdict = VerifierResult(
                    False,
                    {"verifier_ran": False, "isolation_available": False},
                    {"error": str(exc)},
                )
            except (json.JSONDecodeError, Exception) as exc:
                status = "verifier_error"
                verdict = VerifierResult(
                    False,
                    {"verifier_ran": False},
                    {"error": f"{type(exc).__name__}: {exc}"},
                )
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            status = "timeout"
            verdict = VerifierResult(
                False,
                {"task_completed": False},
                {"error": f"task timed out: {exc}", "timed_out": True},
            )
        except SandboxIsolationError as exc:
            status = "isolation_blocked"
            verdict = VerifierResult(
                False,
                {"task_completed": False, "isolation_available": False},
                {"error": str(exc)},
            )
        except Exception as exc:
            status = "error"
            verdict = VerifierResult(
                False,
                {"task_completed": False},
                {"error": f"{type(exc).__name__}: {exc}"},
            )
        finally:
            total_wall_s = round(time.perf_counter() - started, 3)

    ttfts = [s.ttft_ms for s in step_traces]
    return TaskRunReport(
        task_id=task.task_id,
        group=task.group,
        status=status,
        passed=verdict.passed and status not in _FAILED_TASK_STATUSES,
        checks=verdict.checks,
        verifier_details=verdict.details,
        constraint_retention_rate=verdict.constraint_retention_rate,
        total_steps=len(step_traces),
        total_wall_s=total_wall_s,
        total_prompt_tokens=sum(s.prompt_tokens for s in step_traces),
        total_cached_tokens=sum(s.cached_tokens for s in step_traces),
        total_completion_tokens=sum(s.completion_tokens for s in step_traces),
        tool_calls_total=sum(s.tool_calls_valid + s.tool_calls_invalid for s in step_traces),
        tool_calls_valid=sum(s.tool_calls_valid for s in step_traces),
        tool_calls_invalid=sum(s.tool_calls_invalid for s in step_traces),
        unclosed_think_count=sum(1 for s in step_traces if s.unclosed_think),
        loop_aborted=loop_aborted,
        ttft_p50_ms=round(statistics.median(ttfts), 2) if ttfts else 0.0,
        ttft_p95_ms=_percentile(ttfts, 0.95),
        steps=[asdict(s) for s in step_traces],
    )


def _assemble_suite_report(
    reports: Sequence[TaskRunReport],
    *,
    base_url: str,
    model: str,
    requested_tasks: int,
    isolation_mode: IsolationMode,
) -> dict[str, Any]:
    n_tasks = max(len(reports), 1)
    total_prompt = sum(r.total_prompt_tokens for r in reports)
    total_cached = sum(r.total_cached_tokens for r in reports)
    total_tc = sum(r.tool_calls_total for r in reports)
    valid_tc = sum(r.tool_calls_valid for r in reports)
    retentions = [
        r.constraint_retention_rate for r in reports if r.constraint_retention_rate is not None
    ]
    all_ttfts = [float(step["ttft_ms"]) for r in reports for step in r.steps if "ttft_ms" in step]
    return {
        "mode": "run",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "endpoint": base_url,
        "model": model,
        "isolation_mode": isolation_mode,
        "summary": {
            "tasks_requested": requested_tasks,
            "tasks_total": len(reports),
            "tasks_passed": sum(1 for r in reports if r.passed),
            "tasks_errored": sum(1 for r in reports if r.status in _FAILED_TASK_STATUSES),
            "pass_rate": round(sum(1 for r in reports if r.passed) / n_tasks, 4),
            "total_wall_s": round(sum(r.total_wall_s for r in reports), 3),
            "total_steps": sum(r.total_steps for r in reports),
            "total_completion_tokens": sum(r.total_completion_tokens for r in reports),
            "tool_valid_rate": round(valid_tc / total_tc, 4) if total_tc > 0 else 1.0,
            "unclosed_think_count": sum(r.unclosed_think_count for r in reports),
            "loop_abort_count": sum(1 for r in reports if r.loop_aborted),
            "prefix_cache_hit_ratio": (
                round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0
            ),
            "constraint_retention_mean": (
                round(statistics.fmean(retentions), 4) if retentions else None
            ),
            "ttft_p95_ms": _percentile(all_ttfts, 0.95),
        },
        "tasks": [asdict(r) for r in reports],
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def run_agent_suite(
    tasks: Sequence[AgentTaskSpec],
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    timeout_s: float = 180.0,
    max_tokens_per_turn: int = 2048,
    stream: bool = True,
    workspace_parent: Path | None = None,
    isolation_mode: IsolationMode = "strict",
    incremental_out: Path | None = None,
) -> dict[str, Any]:
    """Run all selected autonomous tasks and return a structured JSON report."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    reports: list[TaskRunReport] = []
    for task in tasks:
        report_item = run_single_task(
            task,
            base_url=base_url,
            model=model,
            headers=headers,
            timeout_s=timeout_s,
            max_tokens_per_turn=max_tokens_per_turn,
            stream=stream,
            workspace_parent=workspace_parent,
            isolation_mode=isolation_mode,
        )
        reports.append(report_item)
        if incremental_out is not None:
            partial = _assemble_suite_report(
                reports,
                base_url=base_url,
                model=model,
                requested_tasks=len(tasks),
                isolation_mode=isolation_mode,
            )
            _write_json_atomic(incremental_out, partial)

    return _assemble_suite_report(
        reports,
        base_url=base_url,
        model=model,
        requested_tasks=len(tasks),
        isolation_mode=isolation_mode,
    )


# ---------------------------------------------------------------------------
# Paired R0 vs Candidate Scorecard & first_divergence_turn localizer
# ---------------------------------------------------------------------------


def _mcnemar_exact_p(base_hits: Sequence[bool], cand_hits: Sequence[bool]) -> float:
    b_only = sum(1 for b, c in zip(base_hits, cand_hits, strict=True) if b and not c)
    c_only = sum(1 for b, c in zip(base_hits, cand_hits, strict=True) if c and not b)
    disc = b_only + c_only
    if disc == 0:
        return 1.0
    k = min(b_only, c_only)
    return min(1.0, 2.0 * sum(math.comb(disc, i) for i in range(k + 1)) / (2**disc))


def _flatten_messages_for_kl(messages: Sequence[dict[str, Any]]) -> str:
    """Flatten a message prefix into one reproducible text prompt for ``quant_kl.py``."""
    parts: list[str] = []
    for m in messages:
        role = str(m.get("role", "unknown")).upper()
        content = str(m.get("content") or "")
        tcs = m.get("tool_calls")
        if tcs:
            parts.append(f"[{role}] {content}\nTOOL_CALLS: {json.dumps(tcs, sort_keys=True)}")
        else:
            parts.append(f"[{role}] {content}")
    return "\n\n".join(parts)


def find_first_divergence(
    base_task: dict[str, Any],
    cand_task: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the earliest step where Candidate diverged from R0, plus prefix prompt."""
    b_steps: list[dict[str, Any]] = base_task.get("steps", [])
    c_steps: list[dict[str, Any]] = cand_task.get("steps", [])
    limit = min(len(b_steps), len(c_steps))
    for i in range(limit):
        if b_steps[i].get("action_signature") != c_steps[i].get("action_signature"):
            prefix = b_steps[i].get("messages_before_step") or []
            return {
                "task_id": base_task["task_id"],
                "first_divergence_turn": i,
                "baseline_passed": bool(base_task["passed"]),
                "candidate_passed": bool(cand_task["passed"]),
                "baseline_tool_calls": b_steps[i].get("tool_calls", []),
                "candidate_tool_calls": c_steps[i].get("tool_calls", []),
                "baseline_content_snippet": str(b_steps[i].get("assistant_content", ""))[:200],
                "candidate_content_snippet": str(c_steps[i].get("assistant_content", ""))[:200],
                "divergence_prompt": _flatten_messages_for_kl(prefix),
            }
    if len(b_steps) != len(c_steps):
        prefix = (
            b_steps[limit].get("messages_before_step")
            if len(b_steps) > limit
            else c_steps[limit].get("messages_before_step")
        ) or []
        return {
            "task_id": base_task["task_id"],
            "first_divergence_turn": limit,
            "baseline_passed": bool(base_task["passed"]),
            "candidate_passed": bool(cand_task["passed"]),
            "baseline_steps": len(b_steps),
            "candidate_steps": len(c_steps),
            "divergence_prompt": _flatten_messages_for_kl(prefix),
        }
    return None


def _index_agent_tasks(
    tasks: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    by_id: dict[str, dict[str, Any]] = {}
    dups: list[str] = []
    for task in tasks:
        tid = str(task["task_id"])
        if tid in by_id:
            dups.append(tid)
        else:
            by_id[tid] = task
    return by_id, sorted(set(dups))


def compare_agent_runs(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    export_divergence_prompts: Path | None = None,
) -> dict[str, Any]:
    """Build the 6-metric dual-axis scorecard comparing R0 vs Candidate autonomous runs."""
    base_by_id, dup_base = _index_agent_tasks(baseline_report.get("tasks", []))
    cand_by_id, dup_cand = _index_agent_tasks(candidate_report.get("tasks", []))
    missing_tasks = sorted(set(base_by_id) - set(cand_by_id))
    unexpected_tasks = sorted(set(cand_by_id) - set(base_by_id))
    shared = sorted(set(base_by_id) & set(cand_by_id))
    if not shared:
        raise ValueError("baseline and candidate reports share no task_ids")

    metadata_mismatches: list[dict[str, Any]] = []
    candidate_error_tasks: list[str] = []
    for tid in shared:
        bt = base_by_id[tid]
        ct = cand_by_id[tid]
        if (
            bt.get("group") is not None
            and ct.get("group") is not None
            and bt.get("group") != ct.get("group")
        ):
            metadata_mismatches.append(
                {
                    "task_id": tid,
                    "field": "group",
                    "baseline": bt.get("group"),
                    "candidate": ct.get("group"),
                }
            )
        if str(ct.get("status", "completed")) in _FAILED_TASK_STATUSES:
            candidate_error_tasks.append(tid)

    integrity_errors: list[str] = []
    if dup_base:
        integrity_errors.append(f"duplicate baseline tasks: {dup_base}")
    if dup_cand:
        integrity_errors.append(f"duplicate candidate tasks: {dup_cand}")
    if missing_tasks:
        integrity_errors.append(f"missing candidate tasks: {missing_tasks}")
    if unexpected_tasks:
        integrity_errors.append(f"unexpected candidate tasks: {unexpected_tasks}")
    if metadata_mismatches:
        integrity_errors.append(f"task metadata mismatches: {metadata_mismatches}")
    if candidate_error_tasks:
        integrity_errors.append(f"candidate errored/timed-out tasks: {candidate_error_tasks}")
    integrity_ok = not integrity_errors

    base_hits = [
        bool(base_by_id[tid]["passed"])
        and str(base_by_id[tid].get("status", "completed")) not in _FAILED_TASK_STATUSES
        for tid in shared
    ]
    cand_hits = [
        bool(cand_by_id[tid]["passed"])
        and str(cand_by_id[tid].get("status", "completed")) not in _FAILED_TASK_STATUSES
        for tid in shared
    ]
    base_pass_rate = sum(1 for x in base_hits if x) / len(shared)
    cand_pass_rate = sum(1 for x in cand_hits if x) / len(shared)

    wall_ratios = [
        float(cand_by_id[tid]["total_wall_s"]) / max(float(base_by_id[tid]["total_wall_s"]), 1e-6)
        for tid in shared
    ]
    base_steps_sum = sum(int(base_by_id[tid]["total_steps"]) for tid in shared)
    cand_steps_sum = sum(int(cand_by_id[tid]["total_steps"]) for tid in shared)
    base_toks_sum = sum(int(base_by_id[tid]["total_completion_tokens"]) for tid in shared)
    cand_toks_sum = sum(int(cand_by_id[tid]["total_completion_tokens"]) for tid in shared)

    divergences: list[dict[str, Any]] = []
    regressed_prompts: list[dict[str, Any]] = []
    for tid in shared:
        div = find_first_divergence(base_by_id[tid], cand_by_id[tid])
        if div is not None:
            divergences.append(div)
            if base_by_id[tid]["passed"] and not cand_by_id[tid]["passed"]:
                regressed_prompts.append(
                    {
                        "task_id": tid,
                        "first_divergence_turn": div["first_divergence_turn"],
                        "prompt": div["divergence_prompt"],
                    }
                )

    if export_divergence_prompts is not None:
        export_divergence_prompts.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(item, ensure_ascii=False) for item in regressed_prompts]
        export_divergence_prompts.write_text(
            ("\n".join(lines) + "\n") if lines else "", encoding="utf-8"
        )

    b_sum = baseline_report.get("summary", {})
    c_sum = candidate_report.get("summary", {})
    return {
        "mode": "compare",
        "shared_tasks": len(shared),
        "integrity_ok": integrity_ok,
        "integrity_errors": integrity_errors,
        "duplicate_baseline_tasks": dup_base,
        "duplicate_candidate_tasks": dup_cand,
        "missing_tasks": missing_tasks,
        "unexpected_tasks": unexpected_tasks,
        "metadata_mismatches": metadata_mismatches,
        "candidate_error_tasks": candidate_error_tasks,
        "passed": integrity_ok and cand_pass_rate >= base_pass_rate,
        "scorecard": {
            "1_task_pass_rate": {
                "baseline": round(base_pass_rate, 4),
                "candidate": round(cand_pass_rate, 4),
                "delta_pp": round((cand_pass_rate - base_pass_rate) * 100.0, 3),
                "mcnemar_p_value": round(_mcnemar_exact_p(base_hits, cand_hits), 6),
                "regressed_tasks": [
                    tid
                    for tid in shared
                    if base_by_id[tid]["passed"] and not cand_by_id[tid]["passed"]
                ],
            },
            "2_time_to_solved": {
                "median_wall_ratio_cand_over_base": round(statistics.median(wall_ratios), 3),
                "baseline_total_wall_s": round(
                    sum(float(base_by_id[tid]["total_wall_s"]) for tid in shared), 3
                ),
                "candidate_total_wall_s": round(
                    sum(float(cand_by_id[tid]["total_wall_s"]) for tid in shared), 3
                ),
            },
            "3_turn_and_token_efficiency": {
                "turn_overhead_ratio": round(cand_steps_sum / max(base_steps_sum, 1), 3),
                "completion_token_ratio": round(cand_toks_sum / max(base_toks_sum, 1), 3),
                "baseline_steps": base_steps_sum,
                "candidate_steps": cand_steps_sum,
            },
            "4_tool_and_reasoning_hygiene": {
                "baseline_tool_valid_rate": b_sum.get("tool_valid_rate"),
                "candidate_tool_valid_rate": c_sum.get("tool_valid_rate"),
                "baseline_unclosed_think": b_sum.get("unclosed_think_count", 0),
                "candidate_unclosed_think": c_sum.get("unclosed_think_count", 0),
                "baseline_loop_aborts": b_sum.get("loop_abort_count", 0),
                "candidate_loop_aborts": c_sum.get("loop_abort_count", 0),
            },
            "5_long_horizon_constraint_retention": {
                "baseline": b_sum.get("constraint_retention_mean"),
                "candidate": c_sum.get("constraint_retention_mean"),
            },
            "6_serving_telemetry": {
                "baseline_prefix_cache_hit_ratio": b_sum.get("prefix_cache_hit_ratio"),
                "candidate_prefix_cache_hit_ratio": c_sum.get("prefix_cache_hit_ratio"),
                "baseline_ttft_p95_ms": b_sum.get("ttft_p95_ms"),
                "candidate_ttft_p95_ms": c_sum.get("ttft_p95_ms"),
            },
        },
        "divergences": [
            {k: v for k, v in d.items() if k != "divergence_prompt"} for d in divergences
        ],
        "exported_regression_prompts": len(regressed_prompts),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Autonomous end-to-end agentic task evaluation harness."
    )
    p.add_argument("--mode", choices=("run", "compare"), required=True)
    p.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible base URL.")
    p.add_argument("--model", default="local", help="Served model identifier.")
    p.add_argument("--api-key", default=None)
    p.add_argument("--api-key-file", type=Path, default=None)
    p.add_argument(
        "--tasks",
        default=",".join(ALL_TASK_GROUPS),
        help="Comma-separated task groups from A-D.",
    )
    p.add_argument("--browser-verify", action="store_true", help="Enable Playwright check (A).")
    p.add_argument("--repo-files", type=int, default=24, help="File count for Group B repo.")
    p.add_argument("--horizon-turns", type=int, default=5, help="Turn count for Group C.")
    p.add_argument("--filler-kb", type=int, default=2, help="Per-turn archive KB for Group C.")
    p.add_argument("--doc-kb", type=int, default=16, help="Financial archive KB for Group D.")
    p.add_argument(
        "--pure-kv",
        action="store_true",
        help="Embed Group D archive directly in prompt and disable shell/read tools.",
    )
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--isolation-mode",
        choices=("strict", "trusted_local"),
        default="strict",
        help="Subprocess confinement mode (strict fails closed without bubblewrap).",
    )
    p.add_argument("--baseline-report", type=Path, default=None)
    p.add_argument("--candidate-report", type=Path, default=None)
    p.add_argument("--export-divergence-prompts", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mode == "run":
        api_key = args.api_key
        if api_key is None and args.api_key_file is not None:
            api_key = args.api_key_file.read_text(encoding="utf-8").strip()
        selected: list[TaskGroup] = []
        for raw_g in str(args.tasks).split(","):
            g = raw_g.strip()
            if g not in ALL_TASK_GROUPS:
                raise ValueError(f"unknown task group {g!r}; expected one of {ALL_TASK_GROUPS}")
            selected.append(g)  # type: ignore[arg-type]
        tasks = build_task_suite(
            selected,
            browser_verify=bool(args.browser_verify),
            repo_files=int(args.repo_files),
            horizon_turns=int(args.horizon_turns),
            filler_kb=int(args.filler_kb),
            doc_kb=int(args.doc_kb),
            pure_kv=bool(args.pure_kv),
        )
        report = run_agent_suite(
            tasks,
            base_url=str(args.url),
            model=str(args.model),
            api_key=api_key,
            timeout_s=float(args.timeout),
            max_tokens_per_turn=int(args.max_tokens),
            stream=bool(args.stream),
            isolation_mode=args.isolation_mode,
            incremental_out=args.out,
        )
    else:
        if args.baseline_report is None or args.candidate_report is None:
            raise ValueError("--baseline-report and --candidate-report required for compare")
        base_data = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        cand_data = json.loads(args.candidate_report.read_text(encoding="utf-8"))
        report = compare_agent_runs(
            base_data,
            cand_data,
            export_divergence_prompts=args.export_divergence_prompts,
        )

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
