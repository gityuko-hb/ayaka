"""Stdio transport loop for Ayaka's local MCP server (newline-delimited JSON-RPC 2.0).

Uses standard-library binary stream I/O via worker threads for reads so it works identically on
Linux, macOS, and Windows (where ``ProactorEventLoop.connect_read_pipe`` does not accept stdin).
All protocol frames go to ``stdout``; logging stays on ``stderr``.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING, BinaryIO

from ayaka.entrypoints.mcp.protocol import INVALID_REQUEST, PARSE_ERROR, jsonrpc_error
from ayaka.mcp.config import DEFAULT_MAX_MESSAGE_BYTES

if TYPE_CHECKING:
    from ayaka.entrypoints.mcp.server import McpServer

__all__ = ["run_stdio_server"]


async def run_stdio_server(
    server: McpServer,
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
) -> None:
    """Serve newline-delimited JSON-RPC messages until ``stdin`` reaches EOF."""
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    write_lock = asyncio.Lock()
    tasks: set[asyncio.Task[None]] = set()

    async def send(payload: dict[str, object]) -> None:
        encoded = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        async with write_lock:
            out_stream.write(encoded)
            out_stream.flush()

    async def process(raw_line: bytes) -> None:
        if len(raw_line) > max_message_bytes:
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

    try:
        while True:
            raw_line = await asyncio.to_thread(in_stream.readline, max_message_bytes + 1)
            if not raw_line:
                break
            stripped = raw_line.strip()
            if not stripped:
                continue
            task = asyncio.create_task(process(stripped))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
    finally:
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
