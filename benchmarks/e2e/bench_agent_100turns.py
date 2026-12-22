"""100-turn stateful coding-agent evaluation benchmark against ``ayaka serve``.

Drives a 100-turn coding-agent loop over ``POST /v1/responses`` using
``previous_response_id`` and ``truncation="auto"``, alternating user tasks,
simulated ``function_call_output`` tool replies (``read_file``, ``edit_file``,
``run_tests``), and a configurable ``reasoning.effort`` (held constant by default so
prompt-template effort tags do not bust the KV prefix cache, or ``rotate`` to cycle
across ``low`` / ``medium`` / ``high`` / ``max``).

Reports JSON summary metrics suitable for PR tables:

- prefix cache reuse (``cached_tokens`` total, turns with cache hit, cache hit ratio),
- tool-call validity rate: a known tool with exactly its fields (``null`` without tool calls),
- per-phase latency stability (p50/p95 TTFT and TPOT across early, mid, and late turns),
- client process peak RSS (POSIX ``resource.getrusage``; ``null`` on Windows).

Usage::

    uv run python benchmarks/e2e/bench_agent_100turns.py \\
        --url http://127.0.0.1:8000 --model local --turns 100 --api-key-file ~/.ayaka-key
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

_TOOLS: list[dict[str, object]] = [
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a workspace source file by relative path.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "edit_file",
        "description": "Apply a targeted replacement to a source file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "summary": {"type": "string"},
            },
            "required": ["path", "summary"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "run_tests",
        "description": "Execute a targeted pytest module and return pass/fail status.",
        "parameters": {
            "type": "object",
            "properties": {"target": {"type": "string"}},
            "required": ["target"],
            "additionalProperties": False,
        },
    },
]

_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "max")


@dataclass(slots=True)
class TurnResult:
    """Measured telemetry for one turn of the stateful coding-agent session."""

    turn: int
    response_id: str
    effort: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    ttft_ms: float
    total_ms: float
    tpot_ms: float
    tool_calls_seen: int
    tool_calls_valid: int
    status: str


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return round(ordered[idx], 2)


def _rss_mb() -> float | None:
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
        return round(usage / divisor, 2)
    except ImportError:
        return None


def _stream_response(
    url: str,
    payload: dict[str, object],
    headers: dict[str, str],
    timeout: float,
) -> tuple[dict[str, object], float, float]:
    """Stream ``POST /v1/responses`` and return ``(response, ttft_ms, total_ms)``."""
    req = urllib.request.Request(  # noqa: S310  # user-configured server URL
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.perf_counter()
    first_token_at: float | None = None
    final_response: dict[str, object] | None = None
    current_event = ""

    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                current_event = ""
                continue
            if line.startswith("event:"):
                current_event = line[6:].strip()
            elif line.startswith("data:"):
                raw_data = line[5:].lstrip(" ")
                if raw_data == "[DONE]":
                    break
                frame = cast("dict[str, object]", json.loads(raw_data))
                if first_token_at is None and current_event in (
                    "response.output_text.delta",
                    "response.reasoning_text.delta",
                    "response.function_call_arguments.delta",
                ):
                    first_token_at = time.perf_counter()
                if current_event in (
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                ):
                    response_obj = frame.get("response")
                    if isinstance(response_obj, dict):
                        final_response = cast("dict[str, object]", response_obj)

    ended = time.perf_counter()
    total_ms = (ended - started) * 1000.0
    ttft_ms = ((first_token_at - started) * 1000.0) if first_token_at is not None else total_ms
    if final_response is None:
        raise RuntimeError("stream ended without a terminal response event")
    return final_response, ttft_ms, total_ms


def valid_call(name: str, arguments: object) -> bool:
    """Whether a call names one of the tools and gives exactly its fields, all strings."""
    tool = next((tool for tool in _TOOLS if tool["name"] == name), None)
    if tool is None or not isinstance(arguments, str):
        return False
    try:
        parsed: object = json.loads(arguments)
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict):
        return False
    values = cast("dict[str, object]", parsed)
    required = cast("dict[str, list[str]]", tool["parameters"])["required"]
    return set(values) == set(required) and all(isinstance(v, str) for v in values.values())


def _phase_stats(results: list[TurnResult]) -> dict[str, float]:
    ttfts = [r.ttft_ms for r in results]
    tpots = [r.tpot_ms for r in results if r.tpot_ms > 0]
    return {
        "ttft_p50_ms": round(statistics.median(ttfts), 2) if ttfts else 0.0,
        "ttft_p95_ms": _percentile(ttfts, 0.95),
        "tpot_p50_ms": round(statistics.median(tpots), 2) if tpots else 0.0,
        "tpot_p95_ms": _percentile(tpots, 0.95),
    }


def run_benchmark(
    *,
    base_url: str,
    model: str,
    turns: int,
    max_output_tokens: int,
    api_key: str | None,
    timeout: float,
    effort_mode: str = "medium",
) -> dict[str, object]:
    """Execute the stateful multi-turn coding-agent loop and return the summary report."""
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError(f"--url must be an http:// or https:// URL, got {base_url!r}")
    if turns < 1:
        raise ValueError(f"--turns must be >= 1, got {turns}")
    if max_output_tokens < 1:
        raise ValueError(f"--max-output-tokens must be >= 1, got {max_output_tokens}")
    if timeout <= 0:
        raise ValueError(f"--timeout must be > 0, got {timeout}")
    endpoint = base_url.rstrip("/") + "/v1/responses"
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"

    results: list[TurnResult] = []
    previous_id: str | None = None
    pending_tool_outputs: list[dict[str, object]] = []

    for turn in range(1, turns + 1):
        effort = _EFFORTS[(turn - 1) % len(_EFFORTS)] if effort_mode == "rotate" else effort_mode
        if pending_tool_outputs:
            turn_input: object = pending_tool_outputs
            pending_tool_outputs = []
        else:
            turn_input = (
                f"Turn {turn}/{turns}: inspect module_{turn % 7}.py, verify edge cases, "
                f"and propose the next minimal edit."
            )

        payload: dict[str, object] = {
            "model": model,
            "input": turn_input,
            "max_output_tokens": max_output_tokens,
            "temperature": 0.0,
            "stream": True,
            "store": True,
            "truncation": "auto",
            "reasoning": {"effort": effort},
        }
        if previous_id is None:
            payload["instructions"] = (
                "You are a concise coding agent. Use the provided tools when inspecting or "
                "editing files, and keep answers brief."
            )
            payload["tools"] = _TOOLS
        else:
            payload["previous_response_id"] = previous_id

        response, ttft_ms, total_ms = _stream_response(endpoint, payload, headers, timeout)
        resp_id = str(response.get("id", ""))
        status = str(response.get("status", "unknown"))
        if status == "failed" or not resp_id:
            err = response.get("error")
            raise RuntimeError(f"turn {turn} failed (status={status!r}, error={err!r})")
        usage = cast("dict[str, object]", response.get("usage") or {})
        input_tokens = int(cast("int", usage.get("input_tokens") or 0))
        output_tokens = int(cast("int", usage.get("output_tokens") or 0))
        input_details = cast("dict[str, object]", usage.get("input_tokens_details") or {})
        cached_tokens = int(cast("int", input_details.get("cached_tokens") or 0))

        tpot_ms = (total_ms - ttft_ms) / max(1, output_tokens - 1) if output_tokens > 1 else 0.0

        # Validate any function_call items and prepare simulated tool outputs for the next turn.
        output_items = cast("list[object]", response.get("output") or [])
        calls_seen = 0
        calls_valid = 0
        for item in output_items:
            if not isinstance(item, dict):
                continue
            obj = cast("dict[str, object]", item)
            if obj.get("type") != "function_call":
                continue
            calls_seen += 1
            call_id = str(obj.get("call_id") or "")
            name = str(obj.get("name") or "")
            if call_id and valid_call(name, obj.get("arguments")):
                calls_valid += 1
            if call_id:
                pending_tool_outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(
                            {"tool": name, "turn": turn, "status": "ok", "lines": 42}
                        ),
                    }
                )

        previous_id = resp_id
        results.append(
            TurnResult(
                turn=turn,
                response_id=resp_id,
                effort=effort,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                output_tokens=output_tokens,
                ttft_ms=round(ttft_ms, 2),
                total_ms=round(total_ms, 2),
                tpot_ms=round(tpot_ms, 2),
                tool_calls_seen=calls_seen,
                tool_calls_valid=calls_valid,
                status=status,
            )
        )

    total_input = sum(r.input_tokens for r in results)
    total_cached = sum(r.cached_tokens for r in results)
    cache_hit_turns = sum(1 for r in results if r.cached_tokens > 0)
    total_calls = sum(r.tool_calls_seen for r in results)
    valid_calls = sum(r.tool_calls_valid for r in results)

    third = max(1, len(results) // 3)
    return {
        "url": base_url,
        "model": model,
        "turns_completed": len(results),
        "cache": {
            "total_input_tokens": total_input,
            "total_cached_tokens": total_cached,
            "cache_hit_ratio": round(total_cached / total_input, 4) if total_input else 0.0,
            "turns_with_cache_hit": cache_hit_turns,
        },
        "tool_calls": {
            "total": total_calls,
            "valid": valid_calls,
            "validity_rate": round(valid_calls / total_calls, 4) if total_calls else None,
        },
        "latency": {
            "early": _phase_stats(results[:third]),
            "mid": _phase_stats(results[third : 2 * third]),
            "late": _phase_stats(results[2 * third :]),
        },
        "client_peak_rss_mb": _rss_mb(),
        "runs": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the 100-turn stateful coding-agent benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Server root URL")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--turns", type=int, default=100, help="Number of turns to execute")
    parser.add_argument("--max-output-tokens", type=int, default=1024, help="Per-turn output cap")
    parser.add_argument(
        "--effort",
        choices=("minimal", "low", "medium", "high", "max", "rotate"),
        default="medium",
        help="Reasoning effort per turn (default: medium; 'rotate' cycles low/medium/high/max)",
    )
    parser.add_argument("--api-key-file", type=Path, default=None, help="Optional API key file")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout (s)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args(argv)

    api_key: str | None = None
    if args.api_key_file is not None:
        lines = args.api_key_file.read_text(encoding="utf-8").splitlines()
        api_key = lines[0].strip() if lines else ""
        if not api_key:
            print(f"benchmark failed: empty API key file {args.api_key_file}", file=sys.stderr)
            return 1
    try:
        report = run_benchmark(
            base_url=args.url,
            model=args.model,
            turns=args.turns,
            max_output_tokens=args.max_output_tokens,
            api_key=api_key,
            timeout=args.timeout,
            effort_mode=args.effort,
        )
    except (OSError, RuntimeError, ValueError, urllib.error.URLError) as exc:
        print(f"benchmark failed: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
