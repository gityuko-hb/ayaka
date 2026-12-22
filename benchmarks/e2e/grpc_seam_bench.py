"""What the gRPC engine seam adds to streamed tokens: one HTTP client, two servers, same GPU.

Arm ``in-process`` is ``ayaka serve`` with the engine in its own process. Arm ``grpc`` is
``ayaka serve --engine-grpc ADDR``: the HTTP gateway in one process and ``ayaka engine-server`` in
another, every token crossing the seam (a Unix socket or loopback TCP). Both engines load the same
model on the same GPU, each with part of its memory, and the rounds alternate the arms so only one
engine works at a time::

    ayaka engine-server Qwen/Qwen3-8B --listen unix:/tmp/ayaka-engine.sock --memory-ratio 0.45 ...
    ayaka serve Qwen/Qwen3-8B --engine-grpc unix:/tmp/ayaka-engine.sock --port 8201
    ayaka serve Qwen/Qwen3-8B --memory-ratio 0.45 --port 8200 ...

    uv run python benchmarks/e2e/grpc_seam_bench.py --in-process http://127.0.0.1:8200 \\
        --grpc http://127.0.0.1:8201 --in-process-pid server=1234 \\
        --grpc-pid gateway=2345 --grpc-pid engine=2346 --out grpc_seam.json

Or run one arm at a time on a single-GPU machine::

    uv run python benchmarks/e2e/grpc_seam_bench.py --arm in-process --url http://127.0.0.1:8200 \\
        --pid server=1234 --out in_process.json
    uv run python benchmarks/e2e/grpc_seam_bench.py --arm grpc --url http://127.0.0.1:8201 \\
        --pid gateway=2345 --pid engine=2346 --transport uds --out grpc_uds.json
    uv run python benchmarks/e2e/grpc_seam_bench.py --compare in_process.json grpc_uds.json \\
        --out compare_uds.json

Per arm, round and concurrency it streams ``--concurrency`` Chat Completions at once, greedy with
``ignore_eos`` and ``stream_options.include_usage = true`` so real completion token counts come
from the server's final ``usage`` chunk rather than from counting SSE frames:

    tok_s           verified completion_tokens over wall time (``None`` when usage is missing)
    chunk_s         content/reasoning SSE chunks over wall time (always reported separately)
    ttft_ms_*       request sent to first content/reasoning chunk (p50/p90/p99)
    chunk_gap_ms_*  inter-chunk arrival gap (p50/p90/p99; always reported)
    itl_ms_*        inter-token latency (p50/p90/p99; only when verified 1 token per chunk)
    processes       per-PID CPU time/%, CPU ms/token, and RSS/VmHWM MiB (Linux ``/proc``)
    gpu             optional NVML utilization and peak VRAM MiB during the round

The comparison computes ``grpc - in-process`` (``itl_added_ms_p50``, ``chunk_gap_added_ms_p50``,
``ttft_added_ms_p50/p99``) and ``grpc / in-process`` (``tok_s_ratio``, ``chunk_s_ratio``) against
the seam's pre-registered gate (at most 0.3 ms added per token at p50, at least 0.98x throughput,
and zero stream errors). Set ``--sse-coalesce-ms 0`` on both servers so each chunk is one token.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import aiohttp

if TYPE_CHECKING:
    from collections.abc import Sequence

SCHEMA: Final = "ayaka.grpc-seam-bench/2"
GATE_ITL_ADDED_MS_P50_MAX: Final = 0.3
GATE_TOK_S_RATIO_MIN: Final = 0.98

_BENCH_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BENCH_ROOT.parent


# -- prompt, SSE streaming & statistics --------------------------------------------------------


def _build_prompt(salt: int, prompt_chars: int = 0) -> str:
    instruction = f"Count upward from {salt}, one number a line."
    if prompt_chars <= 0 or prompt_chars <= len(instruction):
        return instruction
    prefix = f"Reference note {salt}: "
    pad_target = max(0, prompt_chars - len(prefix) - len(instruction) - 1)
    unit = "context token "
    repeats = math.ceil(pad_target / len(unit))
    padding = (unit * repeats)[:pad_target].rstrip()
    return f"{prefix}{padding} {instruction}" if padding else f"{prefix}{instruction}"


@dataclass(slots=True)
class _StreamResult:
    ttft_ms: float | None
    chunk_gaps_ms: list[float]
    chunks: int
    completion_tokens: int | None
    prompt_tokens: int | None
    finish_reason: str | None
    saw_done: bool
    error: str | None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def one_token_per_chunk(self) -> bool:
        return (
            self.ok
            and self.completion_tokens is not None
            and self.chunks > 0
            and self.completion_tokens == self.chunks
        )


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_sse_error(payload: object) -> str:
    if isinstance(payload, dict):
        message = payload.get("message")
        if isinstance(message, str) and message:
            return message
        return json.dumps(payload, separators=(",", ":"))
    return str(payload)


async def _stream(
    session: aiohttp.ClientSession,
    base: str,
    model: str,
    tokens: int,
    salt: int,
    *,
    prompt_chars: int = 0,
    api_key: str | None = None,
) -> _StreamResult:
    body: dict[str, Any] = {
        "model": model,
        # The salt keeps two streams from sharing a cached prefix beyond the template.
        "messages": [{"role": "user", "content": _build_prompt(salt, prompt_chars)}],
        "max_tokens": tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    url = f"{base.rstrip('/')}/v1/chat/completions"
    start = time.perf_counter()
    first: float | None = None
    stamps: list[float] = []
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    finish_reason: str | None = None
    saw_done = False
    error: str | None = None

    try:
        async with session.post(url, json=body, headers=headers) as response:
            if response.status != 200:
                snippet = (await response.text())[:512].strip()
                detail = f": {snippet}" if snippet else ""
                error = f"HTTP {response.status}{detail}"
            else:
                async for raw in response.content:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":") or not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break
                    chunk = json.loads(data)
                    if not isinstance(chunk, dict):
                        error = f"unexpected SSE payload type: {type(chunk).__name__}"
                        break
                    if "error" in chunk:
                        error = _format_sse_error(chunk["error"])
                        break
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        comp = usage.get("completion_tokens")
                        if _is_int(comp):
                            completion_tokens = comp
                        prompt = usage.get("prompt_tokens")
                        if _is_int(prompt):
                            prompt_tokens = prompt
                    choices = chunk.get("choices")
                    if not isinstance(choices, list):
                        continue
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        reason = choice.get("finish_reason")
                        if reason is not None:
                            finish_reason = str(reason)
                            if finish_reason == "error":
                                error = "stream finished with reason 'error'"
                        delta = choice.get("delta")
                        if not isinstance(delta, dict):
                            continue
                        content = delta.get("content")
                        reasoning = delta.get("reasoning_content")
                        has_text = (isinstance(content, str) and bool(content)) or (
                            isinstance(reasoning, str) and bool(reasoning)
                        )
                        if has_text:
                            now = time.perf_counter()
                            if first is None:
                                first = now - start
                            stamps.append(now)
    except (aiohttp.ClientError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    if error is None and not saw_done:
        if finish_reason is None:
            error = "truncated SSE stream: ended before [DONE] or finish_reason"
        else:
            error = (
                f"truncated SSE stream: ended after finish_reason={finish_reason!r} without [DONE]"
            )

    gaps = [(b - a) * 1000.0 for a, b in itertools.pairwise(stamps)]
    return _StreamResult(
        ttft_ms=(first * 1000.0) if first is not None else None,
        chunk_gaps_ms=gaps,
        chunks=len(stamps),
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        finish_reason=finish_reason,
        saw_done=saw_done,
        error=error,
    )


def _percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated quantile in ``[0, 1]``; safe for empty and single-element inputs."""
    if not values:
        return None
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def _round_opt(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def _median_opt(values: Sequence[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return statistics.median(clean) if clean else None


def _spread(values: Sequence[float | None]) -> dict[str, float | None] | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return {
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
        "stdev": round(statistics.stdev(clean), 4) if len(clean) >= 2 else 0.0,
    }


# -- per-process CPU & RAM monitoring ----------------------------------------------------------


def _parse_pid_spec(specs: Sequence[str]) -> dict[str, int]:
    """Parse ``LABEL=PID`` (or bare ``PID``) CLI specs into an ordered ``{label: pid}`` map."""
    parsed: dict[str, int] = {}
    for raw in specs:
        item = raw.strip()
        if "=" in item:
            label, pid_text = item.split("=", 1)
            label = label.strip()
            pid_text = pid_text.strip()
        else:
            pid_text = item
            label = f"pid-{pid_text}"
        if not label:
            raise ValueError(f"empty process label in {raw!r}")
        if label in parsed:
            raise ValueError(f"duplicate process label {label!r}")
        try:
            pid = int(pid_text)
        except ValueError as exc:
            raise ValueError(f"invalid PID in {raw!r}") from exc
        if pid <= 0:
            raise ValueError(f"PID must be positive in {raw!r}")
        parsed[label] = pid
    return parsed


@dataclass(frozen=True, slots=True)
class _ProcSnapshot:
    user_s: float
    sys_s: float
    rss_mb: float | None
    vm_hwm_mb: float | None


def _default_clk_tck() -> int:
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return 100
    try:
        return int(sysconf("SC_CLK_TCK"))
    except (ValueError, OSError):
        return 100


def _parse_proc_stat(text: str, clk_tck: int) -> tuple[float, float]:
    """Parse ``(utime_s, stime_s)`` from Linux ``/proc/<pid>/stat``."""
    fields = text.rsplit(")", 1)[1].split()
    utime = int(fields[11])
    stime = int(fields[12])
    return utime / clk_tck, stime / clk_tck


def _parse_proc_status(text: str) -> tuple[float | None, float | None]:
    """Parse ``(rss_mb, vm_hwm_mb)`` from Linux ``/proc/<pid>/status``."""
    rss_mb: float | None = None
    vm_hwm_mb: float | None = None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2:
                rss_mb = int(parts[1]) / 1024.0
        elif line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                vm_hwm_mb = int(parts[1]) / 1024.0
    return rss_mb, vm_hwm_mb


def _read_proc_snapshot(
    pid: int, *, proc_root: Path = Path("/proc"), clk_tck: int | None = None
) -> _ProcSnapshot | None:
    """Read CPU and RSS/HWM snapshot for ``pid``; degrades cleanly off Linux."""
    pid_dir = proc_root / str(pid)
    stat_path = pid_dir / "stat"
    if stat_path.exists():
        try:
            ticks = _default_clk_tck() if clk_tck is None else clk_tck
            user_s, sys_s = _parse_proc_stat(stat_path.read_text(encoding="utf-8"), ticks)
            rss_mb: float | None = None
            vm_hwm_mb: float | None = None
            status_path = pid_dir / "status"
            if status_path.exists():
                rss_mb, vm_hwm_mb = _parse_proc_status(status_path.read_text(encoding="utf-8"))
            return _ProcSnapshot(user_s=user_s, sys_s=sys_s, rss_mb=rss_mb, vm_hwm_mb=vm_hwm_mb)
        except (OSError, ValueError, IndexError):
            return None
    if proc_root == Path("/proc") and pid == os.getpid():
        return _ProcSnapshot(user_s=time.process_time(), sys_s=0.0, rss_mb=None, vm_hwm_mb=None)
    return None


class _ProcessMonitor:
    """Samples per-process CPU time and RSS/VmHWM memory across a round."""

    def __init__(
        self,
        pids: Mapping[str, int],
        *,
        sample_interval: float = 0.2,
        proc_root: Path = Path("/proc"),
        clk_tck: int | None = None,
    ) -> None:
        self._pids = dict(pids)
        self._sample_interval = sample_interval
        self._proc_root = proc_root
        self._clk_tck = clk_tck
        self._start: dict[str, _ProcSnapshot | None] = {}
        self._rss_samples: dict[str, list[float]] = {label: [] for label in self._pids}
        self._hwm_samples: dict[str, list[float]] = {label: [] for label in self._pids}
        self._sample_counts: dict[str, int] = dict.fromkeys(self._pids, 0)
        self._task: asyncio.Task[None] | None = None

    def _record(self, label: str, snap: _ProcSnapshot | None) -> None:
        if snap is None:
            return
        self._sample_counts[label] += 1
        if snap.rss_mb is not None:
            self._rss_samples[label].append(snap.rss_mb)
        if snap.vm_hwm_mb is not None:
            self._hwm_samples[label].append(snap.vm_hwm_mb)

    def start(self) -> None:
        for label, pid in self._pids.items():
            snap = _read_proc_snapshot(pid, proc_root=self._proc_root, clk_tck=self._clk_tck)
            self._start[label] = snap
            self._record(label, snap)

    def sample_once(self) -> None:
        for label, pid in self._pids.items():
            snap = _read_proc_snapshot(pid, proc_root=self._proc_root, clk_tck=self._clk_tck)
            self._record(label, snap)

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self._sample_interval)
            self.sample_once()

    def start_background(self) -> None:
        self.start()
        if self._pids and self._sample_interval > 0:
            self._task = asyncio.get_running_loop().create_task(self._loop())

    async def stop(self, wall_s: float, completion_tokens: int | None) -> dict[str, dict[str, Any]]:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

        out: dict[str, dict[str, Any]] = {}
        for label, pid in self._pids.items():
            start_snap = self._start.get(label)
            end_snap = _read_proc_snapshot(pid, proc_root=self._proc_root, clk_tck=self._clk_tck)
            self._record(label, end_snap)
            if start_snap is None or end_snap is None:
                out[label] = {"pid": pid, "available": False}
                continue
            cpu_user_s = max(0.0, end_snap.user_s - start_snap.user_s)
            cpu_sys_s = max(0.0, end_snap.sys_s - start_snap.sys_s)
            cpu_total_s = cpu_user_s + cpu_sys_s
            cpu_pct = (cpu_total_s / wall_s) * 100.0 if wall_s > 0 else None
            cpu_ms_per_token = (
                (cpu_total_s * 1000.0) / completion_tokens if completion_tokens else None
            )
            rss_vals = self._rss_samples[label]
            hwm_vals = self._hwm_samples[label]
            out[label] = {
                "pid": pid,
                "available": True,
                "cpu_user_s": round(cpu_user_s, 6),
                "cpu_sys_s": round(cpu_sys_s, 6),
                "cpu_total_s": round(cpu_total_s, 6),
                "cpu_pct": _round_opt(cpu_pct, 2),
                "cpu_ms_per_token": _round_opt(cpu_ms_per_token, 4),
                "rss_mb_start": _round_opt(start_snap.rss_mb, 2),
                "rss_mb_end": _round_opt(end_snap.rss_mb, 2),
                "rss_mb_peak": _round_opt(max(rss_vals) if rss_vals else None, 2),
                "vm_hwm_mb": _round_opt(max(hwm_vals) if hwm_vals else None, 2),
                "samples": self._sample_counts[label],
            }
        return out


# -- optional NVML GPU utilization monitoring --------------------------------------------------


class _GpuMonitor:
    """Optional NVML sampler; degrades cleanly to ``None`` when unavailable."""

    def __init__(self, gpu_index: int, *, sample_interval: float = 0.2) -> None:
        self._gpu_index = gpu_index
        self._sample_interval = sample_interval
        self._stack: contextlib.ExitStack | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self._gpu_util: list[float] = []
        self._mem_util: list[float] = []
        self._vram_used_mb: list[float] = []
        self._task: asyncio.Task[None] | None = None

    def sample_once(self) -> None:
        if self._nvml is None or self._handle is None:
            return
        try:
            rates = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            self._gpu_util.append(float(rates.gpu))
            self._mem_util.append(float(rates.memory))
        except Exception:  # noqa: S110 - optional telemetry must not break benchmarks
            pass
        try:
            mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._vram_used_mb.append(float(mem.used) / (1024.0 * 1024.0))
        except Exception:  # noqa: S110 - optional telemetry must not break benchmarks
            pass

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self._sample_interval)
            self.sample_once()

    def start_background(self) -> None:
        if self._gpu_index < 0:
            return
        try:
            from ayaka.utils.nvml_utils import nvml_session

            stack = contextlib.ExitStack()
            nvml = stack.enter_context(nvml_session())
            if nvml is None:
                stack.close()
                return
            handle = nvml.nvmlDeviceGetHandleByIndex(self._gpu_index)
        except Exception:
            return
        self._stack = stack
        self._nvml = nvml
        self._handle = handle
        self.sample_once()
        if self._sample_interval > 0:
            self._task = asyncio.get_running_loop().create_task(self._loop())

    async def stop(self) -> dict[str, Any] | None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._nvml is not None:
            self.sample_once()
        if self._stack is not None:
            with contextlib.suppress(Exception):
                self._stack.close()
            self._stack = None
        self._nvml = None
        self._handle = None
        if not self._gpu_util and not self._vram_used_mb:
            return None
        return {
            "index": self._gpu_index,
            "util_pct_mean": _round_opt(statistics.fmean(self._gpu_util), 2)
            if self._gpu_util
            else None,
            "util_pct_p50": _round_opt(_percentile(self._gpu_util, 0.50), 2),
            "util_pct_p99": _round_opt(_percentile(self._gpu_util, 0.99), 2),
            "mem_util_pct_mean": _round_opt(statistics.fmean(self._mem_util), 2)
            if self._mem_util
            else None,
            "vram_used_mb_peak": _round_opt(max(self._vram_used_mb), 2)
            if self._vram_used_mb
            else None,
            "samples": max(len(self._gpu_util), len(self._vram_used_mb)),
        }


# -- environment metadata ----------------------------------------------------------------------


def _git_commit() -> str | None:
    try:
        result = subprocess.run(  # noqa: S603  # fixed argv
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    dirty = subprocess.run(  # noqa: S603  # fixed argv
        ["git", "-C", str(_REPO_ROOT), "diff", "--quiet", "--ignore-cr-at-eol", "HEAD", "--"],  # noqa: S607
        capture_output=True,
        check=False,
    ).returncode
    return result.stdout.strip() + ("-dirty" if dirty else "")


def _machine_info() -> dict[str, Any]:
    bench_dir = str(_BENCH_ROOT)
    added = bench_dir not in sys.path
    if added:
        sys.path.insert(0, bench_dir)
    try:
        import _machine

        return _machine.machine()
    except Exception:
        return {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "gpu": None,
            "os": platform.platform(),
            "cpu": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "commit": _git_commit(),
        }
    finally:
        if added and bench_dir in sys.path:
            sys.path.remove(bench_dir)


# -- round execution, aggregation & comparison -------------------------------------------------


@dataclass(slots=True)
class _RoundOutcome:
    summary: dict[str, Any]
    ttft_samples_ms: list[float]
    chunk_gap_samples_ms: list[float]


async def _round(
    base: str,
    model: str,
    concurrency: int,
    tokens: int,
    salt: int,
    *,
    prompt_chars: int = 0,
    api_key: str | None = None,
    timeout_s: float = 600.0,
    pids: Mapping[str, int] | None = None,
    sample_interval: float = 0.2,
    gpu_index: int = -1,
    proc_root: Path = Path("/proc"),
    clk_tck: int | None = None,
) -> _RoundOutcome:
    proc_mon = _ProcessMonitor(
        pids or {},
        sample_interval=sample_interval,
        proc_root=proc_root,
        clk_tck=clk_tck,
    )
    gpu_mon = _GpuMonitor(gpu_index, sample_interval=sample_interval)
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        proc_mon.start_background()
        gpu_mon.start_background()
        start = time.perf_counter()
        results = await asyncio.gather(
            *(
                _stream(
                    session,
                    base,
                    model,
                    tokens,
                    salt + i,
                    prompt_chars=prompt_chars,
                    api_key=api_key,
                )
                for i in range(concurrency)
            )
        )
        wall = time.perf_counter() - start
        ok_results = [r for r in results if r.ok]
        usage_verified = bool(results) and all(
            r.ok and r.completion_tokens is not None for r in results
        )
        completion_tokens = (
            sum(r.completion_tokens for r in results if r.completion_tokens is not None)
            if usage_verified
            else None
        )
        proc_stats = await proc_mon.stop(wall, completion_tokens)
        gpu_stats = await gpu_mon.stop()

    errors = [r.error for r in results if r.error is not None]
    chunks = sum(r.chunks for r in ok_results)
    prompt_verified = bool(results) and all(r.ok and r.prompt_tokens is not None for r in results)
    prompt_tokens = (
        sum(r.prompt_tokens for r in results if r.prompt_tokens is not None)
        if prompt_verified
        else None
    )
    one_token_per_chunk = bool(results) and all(r.one_token_per_chunk for r in results)
    itl_verified = usage_verified and one_token_per_chunk
    tokens_per_chunk = (
        round(completion_tokens / chunks, 4)
        if (usage_verified and completion_tokens is not None and chunks > 0)
        else None
    )
    tok_s = (
        (completion_tokens / wall)
        if (usage_verified and completion_tokens is not None and wall > 0)
        else None
    )
    chunk_s = (chunks / wall) if (ok_results and wall > 0) else None
    ttfts = [r.ttft_ms for r in ok_results if r.ttft_ms is not None]
    chunk_gaps = [gap for r in ok_results for gap in r.chunk_gaps_ms]

    gap_p50 = _percentile(chunk_gaps, 0.50)
    gap_p90 = _percentile(chunk_gaps, 0.90)
    gap_p99 = _percentile(chunk_gaps, 0.99)
    summary: dict[str, Any] = {
        "wall_s": round(wall, 6),
        "ok_streams": len(ok_results),
        "total_streams": len(results),
        "error_count": len(errors),
        "errors": errors,
        "chunks": chunks,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "usage_verified": usage_verified,
        "one_token_per_chunk": one_token_per_chunk,
        "itl_verified": itl_verified,
        "tokens_per_chunk": tokens_per_chunk,
        "tok_s_source": "usage" if usage_verified else "unverified",
        "tok_s": _round_opt(tok_s),
        "chunk_s": _round_opt(chunk_s),
        "ttft_ms_p50": _round_opt(_percentile(ttfts, 0.50)),
        "ttft_ms_p90": _round_opt(_percentile(ttfts, 0.90)),
        "ttft_ms_p99": _round_opt(_percentile(ttfts, 0.99)),
        "chunk_gap_ms_p50": _round_opt(gap_p50),
        "chunk_gap_ms_p90": _round_opt(gap_p90),
        "chunk_gap_ms_p99": _round_opt(gap_p99),
        "itl_ms_p50": _round_opt(gap_p50) if itl_verified else None,
        "itl_ms_p90": _round_opt(gap_p90) if itl_verified else None,
        "itl_ms_p99": _round_opt(gap_p99) if itl_verified else None,
        "processes": proc_stats,
        "gpu": gpu_stats,
    }
    return _RoundOutcome(summary=summary, ttft_samples_ms=ttfts, chunk_gap_samples_ms=chunk_gaps)


def _summarize_processes(rounds: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    labels: list[str] = []
    for row in rounds:
        for label in row.get("processes", {}):
            if label not in labels:
                labels.append(label)
    out: dict[str, dict[str, Any]] = {}
    for label in labels:
        entries = [row["processes"][label] for row in rounds if label in row.get("processes", {})]
        avail = [e for e in entries if e.get("available")]
        if not avail:
            pid = entries[0].get("pid") if entries else None
            out[label] = {"pid": pid, "available": False}
            continue
        rss_peaks = [e["rss_mb_peak"] for e in avail if e.get("rss_mb_peak") is not None]
        hwm_vals = [e["vm_hwm_mb"] for e in avail if e.get("vm_hwm_mb") is not None]
        out[label] = {
            "pid": avail[0]["pid"],
            "available": True,
            "cpu_user_s_median": _round_opt(_median_opt([e.get("cpu_user_s") for e in avail]), 6),
            "cpu_sys_s_median": _round_opt(_median_opt([e.get("cpu_sys_s") for e in avail]), 6),
            "cpu_total_s_median": _round_opt(_median_opt([e.get("cpu_total_s") for e in avail]), 6),
            "cpu_pct_median": _round_opt(_median_opt([e.get("cpu_pct") for e in avail]), 2),
            "cpu_ms_per_token_median": _round_opt(
                _median_opt([e.get("cpu_ms_per_token") for e in avail]), 4
            ),
            "rss_mb_peak": _round_opt(max(rss_peaks) if rss_peaks else None, 2),
            "vm_hwm_mb_peak": _round_opt(max(hwm_vals) if hwm_vals else None, 2),
        }
    return out


def _summarize_gpu(rounds: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    entries = [row["gpu"] for row in rounds if row.get("gpu") is not None]
    if not entries:
        return None
    vram_peaks = [e["vram_used_mb_peak"] for e in entries if e.get("vram_used_mb_peak") is not None]
    return {
        "index": entries[0]["index"],
        "util_pct_mean_median": _round_opt(
            _median_opt([e.get("util_pct_mean") for e in entries]), 2
        ),
        "util_pct_p50_median": _round_opt(_median_opt([e.get("util_pct_p50") for e in entries]), 2),
        "util_pct_p99_median": _round_opt(_median_opt([e.get("util_pct_p99") for e in entries]), 2),
        "mem_util_pct_mean_median": _round_opt(
            _median_opt([e.get("mem_util_pct_mean") for e in entries]), 2
        ),
        "vram_used_mb_peak": _round_opt(max(vram_peaks) if vram_peaks else None, 2),
    }


def _summarize_rounds(outcomes: Sequence[_RoundOutcome]) -> dict[str, Any]:
    rounds = [o.summary for o in outcomes]
    usage_verified = bool(rounds) and all(r["usage_verified"] for r in rounds)
    itl_verified = bool(rounds) and all(r["itl_verified"] for r in rounds)
    one_token_per_chunk = bool(rounds) and all(r["one_token_per_chunk"] for r in rounds)
    error_count = sum(int(r["error_count"]) for r in rounds)

    scalar_keys = (
        "tok_s",
        "chunk_s",
        "tokens_per_chunk",
        "ttft_ms_p50",
        "ttft_ms_p90",
        "ttft_ms_p99",
        "chunk_gap_ms_p50",
        "chunk_gap_ms_p90",
        "chunk_gap_ms_p99",
        "itl_ms_p50",
        "itl_ms_p90",
        "itl_ms_p99",
    )
    medians: dict[str, Any] = {
        key: _round_opt(_median_opt([r.get(key) for r in rounds])) for key in scalar_keys
    }
    spread: dict[str, Any] = {key: _spread([r.get(key) for r in rounds]) for key in scalar_keys}

    if not usage_verified:
        medians["tok_s"] = None
    if not itl_verified:
        medians["itl_ms_p50"] = None
        medians["itl_ms_p90"] = None
        medians["itl_ms_p99"] = None

    medians["usage_verified"] = usage_verified
    medians["one_token_per_chunk"] = one_token_per_chunk
    medians["itl_verified"] = itl_verified
    medians["tok_s_source"] = "usage" if usage_verified else "unverified"
    medians["error_count"] = error_count
    medians["ok_streams"] = sum(int(r["ok_streams"]) for r in rounds)
    medians["total_streams"] = sum(int(r["total_streams"]) for r in rounds)

    pooled_ttft = [v for o in outcomes for v in o.ttft_samples_ms]
    pooled_gaps = [v for o in outcomes for v in o.chunk_gap_samples_ms]
    pooled: dict[str, Any] = {
        "ttft_samples": len(pooled_ttft),
        "ttft_ms_p50": _round_opt(_percentile(pooled_ttft, 0.50)),
        "ttft_ms_p90": _round_opt(_percentile(pooled_ttft, 0.90)),
        "ttft_ms_p99": _round_opt(_percentile(pooled_ttft, 0.99)),
        "chunk_gap_samples": len(pooled_gaps),
        "chunk_gap_ms_p50": _round_opt(_percentile(pooled_gaps, 0.50)),
        "chunk_gap_ms_p90": _round_opt(_percentile(pooled_gaps, 0.90)),
        "chunk_gap_ms_p99": _round_opt(_percentile(pooled_gaps, 0.99)),
        "itl_ms_p50": _round_opt(_percentile(pooled_gaps, 0.50)) if itl_verified else None,
        "itl_ms_p90": _round_opt(_percentile(pooled_gaps, 0.90)) if itl_verified else None,
        "itl_ms_p99": _round_opt(_percentile(pooled_gaps, 0.99)) if itl_verified else None,
    }

    return {
        "medians": medians,
        "spread": spread,
        "pooled": pooled,
        "processes": _summarize_processes(rounds),
        "gpu": _summarize_gpu(rounds),
        "rounds": rounds,
    }


def _metric(mapping: Mapping[str, Any], primary: str, fallback: str | None = None) -> float | None:
    if primary in mapping:
        val = mapping[primary]
        return float(val) if val is not None else None
    if fallback is not None and fallback in mapping:
        val = mapping[fallback]
        return float(val) if val is not None else None
    return None


def _diff(grpc_val: float | None, in_val: float | None) -> float | None:
    if grpc_val is None or in_val is None:
        return None
    return round(grpc_val - in_val, 4)


def _ratio(grpc_val: float | None, in_val: float | None) -> float | None:
    if grpc_val is None or in_val is None or in_val <= 0:
        return None
    return round(grpc_val / in_val, 4)


def _block_error_count(block: Mapping[str, Any]) -> int:
    medians = block.get("medians")
    if isinstance(medians, Mapping) and _is_int(medians.get("error_count")):
        return int(medians["error_count"])
    rounds = block.get("rounds")
    if isinstance(rounds, list):
        return sum(int(r.get("error_count", 0)) for r in rounds if isinstance(r, Mapping))
    return 0


def _build_comparison_entry(
    in_block: Mapping[str, Any], grpc_block: Mapping[str, Any]
) -> dict[str, Any]:
    m_in = in_block["medians"]
    m_gr = grpc_block["medians"]

    in_itl_p50 = _metric(m_in, "itl_ms_p50", "gap_ms_p50")
    gr_itl_p50 = _metric(m_gr, "itl_ms_p50", "gap_ms_p50")
    in_itl_p99 = _metric(m_in, "itl_ms_p99")
    gr_itl_p99 = _metric(m_gr, "itl_ms_p99")

    in_gap_p50 = _metric(m_in, "chunk_gap_ms_p50", "gap_ms_p50")
    gr_gap_p50 = _metric(m_gr, "chunk_gap_ms_p50", "gap_ms_p50")
    in_gap_p99 = _metric(m_in, "chunk_gap_ms_p99")
    gr_gap_p99 = _metric(m_gr, "chunk_gap_ms_p99")

    in_ttft_p50 = _metric(m_in, "ttft_ms_p50")
    gr_ttft_p50 = _metric(m_gr, "ttft_ms_p50")
    in_ttft_p99 = _metric(m_in, "ttft_ms_p99")
    gr_ttft_p99 = _metric(m_gr, "ttft_ms_p99")

    in_tok_s = _metric(m_in, "tok_s")
    gr_tok_s = _metric(m_gr, "tok_s")
    in_chunk_s = _metric(m_in, "chunk_s")
    gr_chunk_s = _metric(m_gr, "chunk_s")

    itl_added_ms_p50 = _diff(gr_itl_p50, in_itl_p50)
    itl_added_ms_p99 = _diff(gr_itl_p99, in_itl_p99)
    chunk_gap_added_ms_p50 = _diff(gr_gap_p50, in_gap_p50)
    chunk_gap_added_ms_p99 = _diff(gr_gap_p99, in_gap_p99)
    ttft_added_ms_p50 = _diff(gr_ttft_p50, in_ttft_p50)
    ttft_added_ms_p99 = _diff(gr_ttft_p99, in_ttft_p99)
    tok_s_ratio = _ratio(gr_tok_s, in_tok_s)
    chunk_s_ratio = _ratio(gr_chunk_s, in_chunk_s)

    in_errors = _block_error_count(in_block)
    gr_errors = _block_error_count(grpc_block)
    zero_errors = in_errors == 0 and gr_errors == 0
    itl_ok = (
        (itl_added_ms_p50 <= GATE_ITL_ADDED_MS_P50_MAX) if itl_added_ms_p50 is not None else None
    )
    tok_s_ok = (tok_s_ratio >= GATE_TOK_S_RATIO_MIN) if tok_s_ratio is not None else None

    checks = (itl_ok, tok_s_ok, zero_errors)
    if any(c is False for c in checks):
        passed: bool | None = False
    elif any(c is None for c in checks):
        passed = None
    else:
        passed = True

    entry: dict[str, Any] = {
        "in-process": dict(m_in),
        "grpc": dict(m_gr),
        "gap_added_ms_p50": itl_added_ms_p50,
        "itl_added_ms_p50": itl_added_ms_p50,
        "itl_added_ms_p99": itl_added_ms_p99,
        "chunk_gap_added_ms_p50": chunk_gap_added_ms_p50,
        "chunk_gap_added_ms_p99": chunk_gap_added_ms_p99,
        "ttft_added_ms_p50": ttft_added_ms_p50,
        "ttft_added_ms_p99": ttft_added_ms_p99,
        "tok_s_ratio": tok_s_ratio,
        "chunk_s_ratio": chunk_s_ratio,
        "gate": {
            "itl_added_ms_p50_max": GATE_ITL_ADDED_MS_P50_MAX,
            "itl_added_ms_p50_le_0_3": itl_ok,
            "tok_s_ratio_min": GATE_TOK_S_RATIO_MIN,
            "tok_s_ratio_ge_0_98": tok_s_ok,
            "zero_errors": zero_errors,
            "passed": passed,
        },
        "in_process_rounds": in_block.get("rounds", []),
        "grpc_rounds": grpc_block.get("rounds", []),
    }
    if "spread" in in_block or "spread" in grpc_block:
        entry["in_process_spread"] = in_block.get("spread")
        entry["grpc_spread"] = grpc_block.get("spread")
    if "pooled" in in_block or "pooled" in grpc_block:
        entry["in_process_pooled"] = in_block.get("pooled")
        entry["grpc_pooled"] = grpc_block.get("pooled")
    if "processes" in in_block or "processes" in grpc_block:
        entry["in_process_processes"] = in_block.get("processes")
        entry["grpc_processes"] = grpc_block.get("processes")
    if "gpu" in in_block or "gpu" in grpc_block:
        entry["in_process_gpu"] = in_block.get("gpu")
        entry["grpc_gpu"] = grpc_block.get("gpu")
    return entry


def _compare(in_process_path: Path, grpc_path: Path) -> dict[str, Any]:
    in_proc = json.loads(in_process_path.read_text(encoding="utf-8"))
    grpc = json.loads(grpc_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "schema": SCHEMA,
        "command": list(sys.argv),
        "machine": _machine_info(),
        "model": in_proc.get("model"),
        "transport": grpc.get("transport"),
        "prompt_chars": in_proc.get("prompt_chars", 0),
        "tokens": in_proc.get("tokens"),
        "rounds": in_proc.get("rounds"),
        "in_process_source": str(in_process_path),
        "grpc_source": str(grpc_path),
        "in_process_machine": in_proc.get("machine"),
        "grpc_machine": grpc.get("machine"),
        "concurrency": {},
    }
    for key in sorted(in_proc["concurrency"], key=int):
        if key not in grpc["concurrency"]:
            continue
        entry = _build_comparison_entry(in_proc["concurrency"][key], grpc["concurrency"][key])
        out["concurrency"][key] = entry
        print(
            f"compare C={key}: itl_added_ms_p50={entry['itl_added_ms_p50']} ms, "
            f"chunk_gap_added_ms_p50={entry['chunk_gap_added_ms_p50']} ms, "
            f"tok_s_ratio={entry['tok_s_ratio']}, gate={entry['gate']['passed']}",
            flush=True,
        )
    return out


async def _measure_arm(args: argparse.Namespace, base: str, *, salt_offset: int) -> dict[str, Any]:
    pids = _parse_pid_spec(args.pid)
    gpu_index = -1 if args.no_gpu_metrics else args.gpu_index
    await _round(
        base,
        args.model,
        2,
        16,
        0,
        prompt_chars=args.prompt_chars,
        api_key=args.api_key,
        timeout_s=args.timeout,
    )  # warm: graphs replayed, caches filled
    concurrency_out: dict[str, Any] = {}
    for concurrency in args.concurrency:
        outcomes: list[_RoundOutcome] = []
        for index in range(args.rounds):
            salt = 1000 * (index + 1) + salt_offset
            outcomes.append(
                await _round(
                    base,
                    args.model,
                    concurrency,
                    args.tokens,
                    salt,
                    prompt_chars=args.prompt_chars,
                    api_key=args.api_key,
                    timeout_s=args.timeout,
                    pids=pids,
                    sample_interval=args.sample_interval,
                    gpu_index=gpu_index,
                )
            )
        block = _summarize_rounds(outcomes)
        concurrency_out[str(concurrency)] = block
        print(f"{args.arm or 'arm'} C={concurrency}: {json.dumps(block['medians'])}", flush=True)
    return {
        "schema": SCHEMA,
        "command": list(sys.argv),
        "machine": _machine_info(),
        "arm": args.arm,
        "transport": args.transport,
        "url": base,
        "model": args.model,
        "prompt_chars": args.prompt_chars,
        "tokens": args.tokens,
        "rounds": args.rounds,
        "concurrency": concurrency_out,
    }


async def _main(args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "pid", None):
        raise ValueError("--pid requires --arm (use --in-process-pid / --grpc-pid in two-arm mode)")
    arms = {"in-process": args.in_process, "grpc": args.grpc}
    arm_pids = {
        "in-process": _parse_pid_spec(args.in_process_pid),
        "grpc": _parse_pid_spec(args.grpc_pid),
    }
    gpu_index = -1 if args.no_gpu_metrics else args.gpu_index
    out: dict[str, Any] = {
        "schema": SCHEMA,
        "command": list(sys.argv),
        "machine": _machine_info(),
        "model": args.model,
        "transport": args.transport,
        "prompt_chars": args.prompt_chars,
        "tokens": args.tokens,
        "rounds": args.rounds,
        "concurrency": {},
    }
    for base in arms.values():  # warm both: graphs replayed, caches filled
        await _round(
            base,
            args.model,
            2,
            16,
            0,
            prompt_chars=args.prompt_chars,
            api_key=args.api_key,
            timeout_s=args.timeout,
        )
    for concurrency in args.concurrency:
        outcomes_by_arm: dict[str, list[_RoundOutcome]] = {name: [] for name in arms}
        for index in range(args.rounds):
            for name, base in arms.items():
                salt = 1000 * (index + 1) + (0 if name == "in-process" else 500)
                outcomes_by_arm[name].append(
                    await _round(
                        base,
                        args.model,
                        concurrency,
                        args.tokens,
                        salt,
                        prompt_chars=args.prompt_chars,
                        api_key=args.api_key,
                        timeout_s=args.timeout,
                        pids=arm_pids[name],
                        sample_interval=args.sample_interval,
                        gpu_index=gpu_index,
                    )
                )
        in_block = _summarize_rounds(outcomes_by_arm["in-process"])
        grpc_block = _summarize_rounds(outcomes_by_arm["grpc"])
        entry = _build_comparison_entry(in_block, grpc_block)
        out["concurrency"][str(concurrency)] = entry
        print(
            f"concurrency {concurrency}: itl_added_ms_p50={entry['itl_added_ms_p50']} ms, "
            f"chunk_gap_added_ms_p50={entry['chunk_gap_added_ms_p50']} ms, "
            f"tok_s_ratio={entry['tok_s_ratio']}, gate={entry['gate']['passed']}",
            flush=True,
        )
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--in-process", help="base URL of the in-process server")
    parser.add_argument("--grpc", help="base URL of the --engine-grpc gateway")
    parser.add_argument(
        "--arm",
        choices=("in-process", "grpc"),
        help="measure one arm sequentially on a single-GPU machine",
    )
    parser.add_argument("--url", help="base URL of the server when using --arm")
    parser.add_argument(
        "--compare",
        type=Path,
        nargs=2,
        metavar=("IN_PROCESS_JSON", "GRPC_JSON"),
        help="compare two single-arm JSON outputs",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--prompt-chars", type=int, default=0)
    parser.add_argument("--transport", help="transport label recorded in output (e.g. uds, tcp)")
    parser.add_argument("--api-key", help="optional Bearer token sent to the server(s)")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--pid",
        action="append",
        default=[],
        metavar="LABEL=PID",
        help="process to sample for CPU/RAM (repeatable; used in --arm mode)",
    )
    parser.add_argument(
        "--in-process-pid",
        action="append",
        default=[],
        metavar="LABEL=PID",
        help="process to sample for the in-process arm (repeatable)",
    )
    parser.add_argument(
        "--grpc-pid",
        action="append",
        default=[],
        metavar="LABEL=PID",
        help="process to sample for the grpc arm (repeatable)",
    )
    parser.add_argument("--sample-interval", type=float, default=0.2)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--no-gpu-metrics", action="store_true")
    parser.add_argument("--out", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.pid and args.arm is None:
        parser.error("--pid requires --arm (use --in-process-pid / --grpc-pid in two-arm mode)")
    if args.compare is not None:
        result = _compare(args.compare[0], args.compare[1])
    elif args.arm is not None:
        if not args.url:
            parser.error("--arm requires --url")
        offset = 0 if args.arm == "in-process" else 500
        result = asyncio.run(_measure_arm(args, args.url, salt_offset=offset))
    else:
        if not args.in_process or not args.grpc:
            parser.error("pass either --arm/--url, --compare, or both --in-process and --grpc")
        result = asyncio.run(_main(args))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
