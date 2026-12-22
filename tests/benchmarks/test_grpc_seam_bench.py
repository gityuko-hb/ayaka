"""Unit tests for ``benchmarks/e2e/grpc_seam_bench.py``."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

pytest.importorskip("aiohttp")

from aiohttp import web  # needs the importorskip above

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine

_ROOT = Path(__file__).resolve().parents[2]
_BENCH_PATH = _ROOT / "benchmarks" / "e2e" / "grpc_seam_bench.py"


def _load_bench() -> Any:
    spec = importlib.util.spec_from_file_location("grpc_seam_bench", _BENCH_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench()

pytestmark = pytest.mark.unit


def _sse_frame(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode()


def _content_chunk(text: str) -> bytes:
    return _sse_frame(
        {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
    )


def _reasoning_chunk(text: str) -> bytes:
    return _sse_frame(
        {"choices": [{"index": 0, "delta": {"reasoning_content": text}, "finish_reason": None}]}
    )


def _finish_chunk(reason: str = "length") -> bytes:
    return _sse_frame({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})


def _usage_chunk(prompt_tokens: int, completion_tokens: int) -> bytes:
    return _sse_frame(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    )


async def _serve(
    handler: Callable[[web.Request], Coroutine[Any, Any, web.StreamResponse]],
) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        port = int(runner.addresses[0][1])
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


def _run_with_server(
    handler: Callable[[web.Request], Coroutine[Any, Any, web.StreamResponse]],
    coro: Callable[[str], Coroutine[Any, Any, Any]],
) -> Any:
    async def runner() -> Any:
        async for url in _serve(handler):
            return await coro(url)

    return asyncio.run(runner())


class TestStreamAndRound:
    def test_verified_one_token_per_chunk(self) -> None:
        seen_bodies: list[dict[str, Any]] = []
        seen_auth: list[str | None] = []

        async def handler(request: web.Request) -> web.StreamResponse:
            seen_bodies.append(await request.json())
            seen_auth.append(request.headers.get("Authorization"))
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b": keepalive\n\n")
            await resp.write(
                _sse_frame(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "finish_reason": None,
                            }
                        ]
                    }
                )
            )
            for i in range(4):
                await asyncio.sleep(0.004)
                await resp.write(_content_chunk(f"{i}"))
            await resp.write(_finish_chunk("length"))
            await resp.write(_usage_chunk(10, 4))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        outcome = _run_with_server(
            handler,
            lambda url: bench._round(
                url,
                "test-model",
                concurrency=2,
                tokens=4,
                salt=42,
                api_key="secret",
            ),
        )
        s = outcome.summary
        assert len(seen_bodies) == 2
        assert seen_bodies[0]["stream_options"] == {"include_usage": True}
        assert seen_auth == ["Bearer secret", "Bearer secret"]
        assert s["ok_streams"] == 2
        assert s["total_streams"] == 2
        assert s["error_count"] == 0
        assert s["errors"] == []
        assert s["chunks"] == 8
        assert s["completion_tokens"] == 8
        assert s["prompt_tokens"] == 20
        assert s["usage_verified"] is True
        assert s["one_token_per_chunk"] is True
        assert s["itl_verified"] is True
        assert s["tokens_per_chunk"] == 1.0
        assert s["tok_s_source"] == "usage"
        assert s["tok_s"] is not None
        assert s["tok_s"] == pytest.approx(s["chunk_s"], rel=1e-4)
        for q in ("p50", "p90", "p99"):
            assert s[f"ttft_ms_{q}"] is not None
            assert s[f"chunk_gap_ms_{q}"] is not None
            assert s[f"itl_ms_{q}"] == s[f"chunk_gap_ms_{q}"]

    def test_multi_token_per_chunk_disables_itl(self) -> None:
        async def handler(request: web.Request) -> web.StreamResponse:
            await request.read()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for i in range(4):
                await asyncio.sleep(0.002)
                chunk = _reasoning_chunk(f"r{i}") if i == 0 else _content_chunk(f"abc{i}")
                await resp.write(chunk)
            await resp.write(_finish_chunk("length"))
            await resp.write(_usage_chunk(8, 12))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        outcome = _run_with_server(
            handler,
            lambda url: bench._round(url, "test-model", concurrency=2, tokens=12, salt=7),
        )
        s = outcome.summary
        assert s["error_count"] == 0
        assert s["chunks"] == 8
        assert s["completion_tokens"] == 24
        assert s["usage_verified"] is True
        assert s["one_token_per_chunk"] is False
        assert s["itl_verified"] is False
        assert s["tokens_per_chunk"] == 3.0
        assert s["tok_s_source"] == "usage"
        assert s["tok_s"] is not None
        assert s["chunk_s"] is not None
        assert s["tok_s"] == pytest.approx(3.0 * s["chunk_s"], abs=1e-2)
        for q in ("p50", "p90", "p99"):
            assert s[f"chunk_gap_ms_{q}"] is not None
            assert s[f"itl_ms_{q}"] is None

        summarized = bench._summarize_rounds([outcome])
        assert summarized["medians"]["usage_verified"] is True
        assert summarized["medians"]["itl_verified"] is False
        for q in ("p50", "p90", "p99"):
            assert summarized["medians"][f"itl_ms_{q}"] is None
            assert summarized["pooled"][f"itl_ms_{q}"] is None

    def test_missing_usage_marks_tok_s_and_itl_unverified(self) -> None:
        async def handler(request: web.Request) -> web.StreamResponse:
            await request.read()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for i in range(3):
                await asyncio.sleep(0.002)
                await resp.write(_content_chunk(f"t{i}"))
            await resp.write(_finish_chunk("length"))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        outcome = _run_with_server(
            handler,
            lambda url: bench._round(url, "test-model", concurrency=1, tokens=3, salt=1),
        )
        s = outcome.summary
        assert s["ok_streams"] == 1
        assert s["usage_verified"] is False
        assert s["completion_tokens"] is None
        assert s["tok_s"] is None
        assert s["tok_s_source"] == "unverified"
        assert s["chunk_s"] is not None
        assert s["chunk_s"] > 0
        assert s["itl_verified"] is False
        assert s["itl_ms_p50"] is None
        assert s["chunk_gap_ms_p50"] is not None

    @pytest.mark.parametrize(
        "mode",
        ["http_500", "sse_error", "truncated", "truncated_after_finish"],
    )
    def test_stream_errors_are_recorded_without_crashing(self, mode: str) -> None:
        async def handler(request: web.Request) -> web.StreamResponse:
            await request.read()
            if mode == "http_500":
                return web.Response(status=500, text="backend unavailable")
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(_content_chunk("hi"))
            if mode == "sse_error":
                await resp.write(_sse_frame({"error": {"message": "engine died"}}))
            elif mode == "truncated_after_finish":
                await resp.write(_finish_chunk("length"))
                await resp.write(_usage_chunk(6, 1))
            await resp.write_eof()
            return resp

        outcome = _run_with_server(
            handler,
            lambda url: bench._round(url, "test-model", concurrency=2, tokens=4, salt=5),
        )
        s = outcome.summary
        assert s["ok_streams"] == 0
        assert s["total_streams"] == 2
        assert s["error_count"] == 2
        assert len(s["errors"]) == 2
        assert s["usage_verified"] is False
        assert s["tok_s"] is None
        assert s["itl_verified"] is False
        if mode == "http_500":
            assert all("HTTP 500" in err for err in s["errors"])
        elif mode == "sse_error":
            assert all("engine died" in err for err in s["errors"])
        else:
            assert all("[DONE]" in err and "truncated" in err.lower() for err in s["errors"])

    def test_build_prompt_preserves_default_and_pads_long_prompts(self) -> None:
        short = bench._build_prompt(1001, 0)
        assert short == "Count upward from 1001, one number a line."
        padded = bench._build_prompt(1001, 500)
        assert padded.endswith("Count upward from 1001, one number a line.")
        assert len(padded) >= 490


class TestStats:
    def test_percentile_edge_cases_and_linear_interpolation(self) -> None:
        assert bench._percentile([], 0.50) is None
        assert bench._percentile([42.0], 0.50) == 42.0
        assert bench._percentile([42.0], 0.99) == 42.0
        assert bench._percentile([10.0, 20.0], 0.50) == 15.0
        assert bench._percentile([10.0, 20.0], 0.90) == pytest.approx(19.0)
        vals = [float(i) for i in range(101)]
        assert bench._percentile(vals, 0.50) == pytest.approx(50.0)
        assert bench._percentile(vals, 0.90) == pytest.approx(90.0)
        assert bench._percentile(vals, 0.99) == pytest.approx(99.0)

    def test_spread_filters_none_and_handles_single_value(self) -> None:
        assert bench._spread([]) is None
        assert bench._spread([None, None]) is None
        assert bench._spread([5.0, None]) == {"min": 5.0, "max": 5.0, "stdev": 0.0}
        sp = bench._spread([10.0, 12.0, 14.0])
        assert sp == {"min": 10.0, "max": 14.0, "stdev": 2.0}


class TestProcessMonitoring:
    @pytest.mark.parametrize(
        ("specs", "expected"),
        [
            (["gateway=123", "engine=456"], {"gateway": 123, "engine": 456}),
            (["789"], {"pid-789": 789}),
        ],
    )
    def test_parse_pid_spec_valid(self, specs: list[str], expected: dict[str, int]) -> None:
        assert bench._parse_pid_spec(specs) == expected

    @pytest.mark.parametrize(
        "specs",
        [["gateway=0"], ["gateway=-1"], ["=123"], ["gateway=abc"], ["a=1", "a=2"]],
    )
    def test_parse_pid_spec_invalid(self, specs: list[str]) -> None:
        with pytest.raises(ValueError, match=r"PID|label"):
            bench._parse_pid_spec(specs)

    def test_parse_proc_stat_handles_spaces_and_parens_in_comm(self) -> None:
        # Fields after ')': state(0) ppid(1) pgrp(2) session(3) tty(4) tpgid(5) flags(6)
        # minflt(7) cminflt(8) majflt(9) cmajflt(10) utime(11) stime(12)
        stat = "42 (ayaka (worker) 1) S 1 1 1 0 -1 0 0 0 0 0 250 50 0 0"
        user_s, sys_s = bench._parse_proc_stat(stat, clk_tck=100)
        assert user_s == pytest.approx(2.5)
        assert sys_s == pytest.approx(0.5)

    def test_process_monitor_tracks_multiple_processes(self, tmp_path: Path) -> None:
        def write_proc(
            pid: int, comm: str, utime: int, stime: int, rss_kb: int, hwm_kb: int
        ) -> None:
            pdir = tmp_path / str(pid)
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "stat").write_text(
                f"{pid} ({comm}) S 1 1 1 0 -1 0 0 0 0 0 {utime} {stime} 0 0\n",
                encoding="utf-8",
            )
            (pdir / "status").write_text(
                f"Name:\t{comm}\nVmHWM:\t{hwm_kb} kB\nVmRSS:\t{rss_kb} kB\n",
                encoding="utf-8",
            )

        write_proc(101, "ayaka gateway", 100, 20, 102400, 112640)
        write_proc(102, "ayaka (engine)", 400, 80, 2048000, 2048000)

        mon = bench._ProcessMonitor(
            {"gateway": 101, "engine": 102, "missing": 999},
            sample_interval=0.0,
            proc_root=tmp_path,
            clk_tck=100,
        )
        mon.start()
        # Spike RSS during the round.
        write_proc(101, "ayaka gateway", 125, 30, 153600, 153600)
        write_proc(102, "ayaka (engine)", 450, 90, 2150400, 2150400)
        mon.sample_once()
        # Settle lower at round end.
        write_proc(101, "ayaka gateway", 150, 40, 122880, 153600)
        write_proc(102, "ayaka (engine)", 500, 100, 2097152, 2150400)

        result = asyncio.run(mon.stop(wall_s=2.0, completion_tokens=100))
        gw = result["gateway"]
        assert gw["available"] is True
        assert gw["cpu_user_s"] == pytest.approx(0.5)
        assert gw["cpu_sys_s"] == pytest.approx(0.2)
        assert gw["cpu_total_s"] == pytest.approx(0.7)
        assert gw["cpu_pct"] == pytest.approx(35.0)
        assert gw["cpu_ms_per_token"] == pytest.approx(7.0)
        assert gw["rss_mb_start"] == pytest.approx(100.0)
        assert gw["rss_mb_end"] == pytest.approx(120.0)
        assert gw["rss_mb_peak"] == pytest.approx(150.0)
        assert gw["vm_hwm_mb"] == pytest.approx(150.0)
        assert gw["samples"] == 3

        eng = result["engine"]
        assert eng["available"] is True
        assert eng["cpu_total_s"] == pytest.approx(1.2)
        assert eng["rss_mb_peak"] == pytest.approx(2100.0)
        assert result["missing"] == {"pid": 999, "available": False}


class TestCompareAndCli:
    def _arm_json(
        self,
        *,
        itl_p50: float | None,
        tok_s: float | None,
        chunk_gap_p50: float = 10.0,
        chunk_s: float = 100.0,
        error_count: int = 0,
    ) -> dict[str, Any]:
        return {
            "schema": bench.SCHEMA,
            "model": "m",
            "tokens": 16,
            "rounds": 2,
            "concurrency": {
                "8": {
                    "medians": {
                        "itl_ms_p50": itl_p50,
                        "itl_ms_p99": itl_p50,
                        "chunk_gap_ms_p50": chunk_gap_p50,
                        "chunk_gap_ms_p99": chunk_gap_p50,
                        "ttft_ms_p50": 20.0,
                        "ttft_ms_p99": 25.0,
                        "tok_s": tok_s,
                        "chunk_s": chunk_s,
                        "error_count": error_count,
                    },
                    "rounds": [{"error_count": error_count}],
                }
            },
        }

    def test_compare_gate_pass_fail_and_unverified(self, tmp_path: Path) -> None:
        in_p = tmp_path / "in.json"
        gr_p = tmp_path / "gr.json"

        # Pass
        in_p.write_text(json.dumps(self._arm_json(itl_p50=10.0, tok_s=100.0)), encoding="utf-8")
        gr_p.write_text(
            json.dumps(self._arm_json(itl_p50=10.2, chunk_gap_p50=10.2, tok_s=98.5, chunk_s=98.5)),
            encoding="utf-8",
        )
        res = bench._compare(in_p, gr_p)["concurrency"]["8"]
        assert res["itl_added_ms_p50"] == pytest.approx(0.2)
        assert res["gap_added_ms_p50"] == pytest.approx(0.2)
        assert res["tok_s_ratio"] == pytest.approx(0.985)
        assert res["gate"]["passed"] is True

        # Fail on latency
        gr_p.write_text(
            json.dumps(self._arm_json(itl_p50=10.5, chunk_gap_p50=10.5, tok_s=99.0)),
            encoding="utf-8",
        )
        res = bench._compare(in_p, gr_p)["concurrency"]["8"]
        assert res["gate"]["itl_added_ms_p50_le_0_3"] is False
        assert res["gate"]["passed"] is False

        # Fail on throughput
        gr_p.write_text(
            json.dumps(self._arm_json(itl_p50=10.1, chunk_gap_p50=10.1, tok_s=97.0)),
            encoding="utf-8",
        )
        res = bench._compare(in_p, gr_p)["concurrency"]["8"]
        assert res["gate"]["tok_s_ratio_ge_0_98"] is False
        assert res["gate"]["passed"] is False

        # Fail on stream errors
        gr_p.write_text(
            json.dumps(self._arm_json(itl_p50=10.1, chunk_gap_p50=10.1, tok_s=99.5, error_count=1)),
            encoding="utf-8",
        )
        res = bench._compare(in_p, gr_p)["concurrency"]["8"]
        assert res["gate"]["zero_errors"] is False
        assert res["gate"]["passed"] is False

        # Unverified ITL keeps explicit None and yields gate.passed = None
        in_p.write_text(
            json.dumps(self._arm_json(itl_p50=None, chunk_gap_p50=10.0, tok_s=100.0)),
            encoding="utf-8",
        )
        gr_p.write_text(
            json.dumps(self._arm_json(itl_p50=None, chunk_gap_p50=10.4, tok_s=99.0)),
            encoding="utf-8",
        )
        res = bench._compare(in_p, gr_p)["concurrency"]["8"]
        assert res["itl_added_ms_p50"] is None
        assert res["chunk_gap_added_ms_p50"] == pytest.approx(0.4)
        assert res["gate"]["passed"] is None

    def test_compare_supports_legacy_v1_json(self, tmp_path: Path) -> None:
        in_p = tmp_path / "in_v1.json"
        gr_p = tmp_path / "gr_v1.json"
        v1_in = {
            "model": "m",
            "tokens": 256,
            "rounds": 5,
            "concurrency": {
                "1": {
                    "medians": {
                        "gap_ms_p50": 17.0,
                        "gap_ms_p90": 17.5,
                        "ttft_ms_p50": 70.0,
                        "tok_s": 58.0,
                    },
                    "rounds": [],
                }
            },
        }
        v1_gr = {
            "model": "m",
            "tokens": 256,
            "rounds": 5,
            "concurrency": {
                "1": {
                    "medians": {
                        "gap_ms_p50": 17.2,
                        "gap_ms_p90": 17.8,
                        "ttft_ms_p50": 72.0,
                        "tok_s": 57.5,
                    },
                    "rounds": [],
                }
            },
        }
        in_p.write_text(json.dumps(v1_in), encoding="utf-8")
        gr_p.write_text(json.dumps(v1_gr), encoding="utf-8")
        entry = bench._compare(in_p, gr_p)["concurrency"]["1"]
        assert entry["itl_added_ms_p50"] == pytest.approx(0.2)
        assert entry["chunk_gap_added_ms_p50"] == pytest.approx(0.2)
        assert entry["ttft_added_ms_p50"] == pytest.approx(2.0)
        assert entry["tok_s_ratio"] == pytest.approx(round(57.5 / 58.0, 4))
        assert entry["gate"]["passed"] is True

    def test_measure_arm_and_compare_end_to_end(self, tmp_path: Path) -> None:
        async def handler(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            n = int(body["max_tokens"])
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            for i in range(n):
                await asyncio.sleep(0.001)
                await resp.write(_content_chunk(f"{i % 10}"))
            await resp.write(_finish_chunk("length"))
            await resp.write(_usage_chunk(6, n))
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def run_flow(url: str) -> dict[str, Any]:
            parser = bench._build_parser()
            in_out = tmp_path / "out" / "in_proc.json"
            gr_out = tmp_path / "out" / "grpc.json"
            in_args = parser.parse_args(
                [
                    "--arm",
                    "in-process",
                    "--url",
                    url,
                    "--model",
                    "mock",
                    "--tokens",
                    "3",
                    "--rounds",
                    "2",
                    "--concurrency",
                    "1",
                    "--no-gpu-metrics",
                    "--out",
                    str(in_out),
                ]
            )
            in_res = await bench._measure_arm(in_args, url, salt_offset=0)
            in_out.parent.mkdir(parents=True, exist_ok=True)
            in_out.write_text(json.dumps(in_res), encoding="utf-8")

            gr_args = parser.parse_args(
                [
                    "--arm",
                    "grpc",
                    "--url",
                    url,
                    "--transport",
                    "uds",
                    "--model",
                    "mock",
                    "--tokens",
                    "3",
                    "--rounds",
                    "2",
                    "--concurrency",
                    "1",
                    "--no-gpu-metrics",
                ]
            )
            gr_res = await bench._measure_arm(gr_args, url, salt_offset=500)
            gr_out.write_text(json.dumps(gr_res), encoding="utf-8")

            assert in_res["schema"] == "ayaka.grpc-seam-bench/2"
            assert gr_res["transport"] == "uds"
            assert "command" in in_res
            assert isinstance(in_res["command"], list)
            assert "machine" in in_res
            assert isinstance(in_res["machine"], dict)
            block = in_res["concurrency"]["1"]
            assert {"medians", "spread", "pooled", "processes", "gpu", "rounds"} <= set(block)
            assert block["medians"]["usage_verified"] is True
            assert block["medians"]["itl_verified"] is True
            assert block["pooled"]["chunk_gap_samples"] == 4

            both_args = parser.parse_args(
                [
                    "--in-process",
                    url,
                    "--grpc",
                    url,
                    "--model",
                    "mock",
                    "--tokens",
                    "3",
                    "--rounds",
                    "1",
                    "--concurrency",
                    "1",
                    "--no-gpu-metrics",
                ]
            )
            both_res = await bench._main(both_args)
            assert both_res["schema"] == "ayaka.grpc-seam-bench/2"
            assert "gate" in both_res["concurrency"]["1"]

            cmp_out = tmp_path / "out" / "compare.json"
            bench.main(["--compare", str(in_out), str(gr_out), "--out", str(cmp_out)])
            assert cmp_out.exists()
            return json.loads(cmp_out.read_text(encoding="utf-8"))

        compared = _run_with_server(handler, run_flow)
        assert compared["schema"] == "ayaka.grpc-seam-bench/2"
        assert compared["transport"] == "uds"
        assert "1" in compared["concurrency"]
        assert "gate" in compared["concurrency"]["1"]

    @pytest.mark.parametrize(
        "argv",
        [
            [
                "--in-process",
                "http://127.0.0.1:8200",
                "--grpc",
                "http://127.0.0.1:8201",
                "--pid",
                "server=123",
            ],
            ["--compare", "a.json", "b.json", "--pid", "123"],
        ],
    )
    def test_pid_without_arm_errors_cleanly(
        self, argv: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as exc_info:
            bench.main(argv)
        assert exc_info.value.code == 2
        err = capsys.readouterr().err
        assert "--pid requires --arm" in err

    def test_main_coro_rejects_pid_without_arm(self) -> None:
        args = bench._build_parser().parse_args(
            [
                "--in-process",
                "http://127.0.0.1:8200",
                "--grpc",
                "http://127.0.0.1:8201",
                "--pid",
                "123",
            ]
        )
        with pytest.raises(ValueError, match="--pid requires --arm"):
            asyncio.run(bench._main(args))
