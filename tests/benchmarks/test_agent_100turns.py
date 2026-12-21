"""The 100-turn agent evaluation: what it reads from a stream and what it counts as a valid call."""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

pytestmark = pytest.mark.unit

_SCRIPT = Path(__file__).parents[2] / "benchmarks" / "e2e" / "bench_agent_100turns.py"


@pytest.fixture(scope="module")
def bench() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("bench_agent_100turns", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def _serve(frames: list[tuple[str, dict[str, Any]]]) -> tuple[str, http.server.HTTPServer]:
    class Stream(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for event, data in frames:
                self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/v1/responses", server


@pytest.mark.parametrize("delta", ["output_text", "reasoning_text", "function_call_arguments"])
@pytest.mark.parametrize("end", ["completed", "incomplete", "failed"])
def test_a_stream_gives_its_last_response_and_the_first_token_time(
    bench: ModuleType, delta: str, end: str
) -> None:
    url, server = _serve(
        [
            ("response.created", {"response": {"id": "r", "status": "in_progress"}}),
            (f"response.{delta}.delta", {"delta": "a"}),
            (f"response.{end}", {"response": {"id": "r", "status": end}}),
        ]
    )
    try:
        response, ttft, total = bench._stream_response(url, {}, {}, 5.0)
    finally:
        server.shutdown()
        server.server_close()

    assert response == {"id": "r", "status": end}
    assert 0 < ttft < total


def test_a_stream_cut_before_its_end_is_an_error(bench: ModuleType) -> None:
    url, server = _serve([("response.output_text.delta", {"delta": "a"})])
    try:
        with pytest.raises(RuntimeError, match="terminal"):
            bench._stream_response(url, {}, {}, 5.0)
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("name", "arguments", "valid"),
    [
        ("read_file", '{"path": "a.py"}', True),
        ("edit_file", '{"path": "a.py", "summary": "s"}', True),
        ("edit_file", '{"path": "a.py"}', False),
        ("read_file", '{"path": "a.py", "extra": "x"}', False),
        ("read_file", '{"path": 3}', False),
        ("read_file", "{}", False),
        ("read_file", "[]", False),
        ("read_file", '{"path"', False),
        ("read_file", None, False),
        ("delete_file", '{"path": "a.py"}', False),
    ],
)
def test_a_valid_call_names_a_tool_and_gives_its_fields(
    bench: ModuleType, name: str, arguments: str | None, valid: bool
) -> None:
    assert bench.valid_call(name, arguments) is valid
