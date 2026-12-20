"""Stdio transport loop for Ayaka's local MCP server (newline-delimited JSON-RPC 2.0).

Uses standard-library binary stream I/O via worker threads for reads so it works identically on
Linux, macOS, and Windows (where ``ProactorEventLoop.connect_read_pipe`` does not accept stdin).
All protocol frames go to ``stdout``; logging stays on ``stderr``.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING, BinaryIO, Final

from ayaka.entrypoints.mcp.protocol import INVALID_REQUEST, PARSE_ERROR, jsonrpc_error
from ayaka.mcp.config import DEFAULT_MAX_MESSAGE_BYTES

if TYPE_CHECKING:
    from ayaka.entrypoints.mcp.server import McpServer

__all__ = ["run_stdio_server"]

_MAX_CONCURRENT_REQUESTS: Final = 32


def _read_bounded_line(in_stream: BinaryIO, max_message_bytes: int) -> tuple[bytes, bool]:
    """Read one newline-terminated line, draining any remainder past ``max_message_bytes``."""
    raw_line = in_stream.readline(max_message_bytes + 1)
    if not raw_line:
        return b"", False
    if len(raw_line) > max_message_bytes and not raw_line.endswith(b"\n"):
        while True:
            discarded = in_stream.readline(65536)
            if not discarded or discarded.endswith(b"\n"):
                break
        return raw_line, True
    return raw_line, len(raw_line) > max_message_bytes


def _write_frame(out_stream: BinaryIO, encoded: bytes) -> None:
    out_stream.write(encoded)
    out_stream.flush()


async def run_stdio_server(
    server: McpServer,
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    max_concurrent_requests: int = _MAX_CONCURRENT_REQUESTS,
) -> None:
    """Serve newline-delimited JSON-RPC messages until ``stdin`` reaches EOF."""
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    write_lock = asyncio.Lock()
    slots = asyncio.Semaphore(max(1, max_concurrent_requests))
    tasks: set[asyncio.Task[None]] = set()
    pipe_closed = False

    async def send(payload: dict[str, object]) -> None:
        nonlocal pipe_closed
        if pipe_closed:
            return
        encoded = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        async with write_lock:
            if pipe_closed:
                return
            try:
                await asyncio.to_thread(_write_frame, out_stream, encoded)
            except (BrokenPipeError, OSError):
                pipe_closed = True

    async def process(raw_line: bytes, *, oversized: bool) -> None:
        try:
            if oversized:
                await send(
                    jsonrpc_error(
                        None,
                        INVALID_REQUEST,
                        f"message exceeds {max_message_bytes} byte limit",
                    )
                )
                return
            try:
                decoded = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                await send(jsonrpc_error(None, PARSE_ERROR, f"invalid JSON: {exc}"))
                return
            reply = await server.handle_message(decoded, remote_is_loopback=True)
            if reply is not None:
                await send(reply)
        finally:
            slots.release()

    try:
        while not pipe_closed:
            raw_line, oversized = await asyncio.to_thread(
                _read_bounded_line, in_stream, max_message_bytes
            )
            if not raw_line:
                break
            if not oversized:
                stripped = raw_line.strip()
                if not stripped:
                    continue
            else:
                stripped = raw_line
            await slots.acquire()
            task = asyncio.create_task(process(stripped, oversized=oversized))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    finally:
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
