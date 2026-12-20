"""stdio transport: a child process speaking newline-delimited JSON-RPC.

Operational guarantees:

* One reader task owns ``stdout`` and feeds the session so overlapping requests can complete out of
  order without mixing lines.
* ``stderr`` is continuously drained so a chatty server cannot deadlock on a full pipe; the tail
  lines are attached to the error if the process exits unexpectedly.
* Non-JSON lines on ``stdout`` (such as start-up banners) are logged and skipped.
* ``close`` is graceful (close stdin -> wait -> terminate -> wait -> kill) and a weakref finalizer
  cleans up any child left behind without an explicit ``close``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import weakref
from collections import deque
from typing import TYPE_CHECKING, Any, Final

from ayaka.mcp.errors import McpConnectionClosedError, McpProtocolError, McpTransportError
from ayaka.mcp.transports.base import McpTransport

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ayaka.mcp.config import McpProcessSource

__all__ = ["ProcessTransport"]

_LOGGER = logging.getLogger(__name__)
_GRACE_SECS: Final = 2.0
_STDERR_TAIL_LINES: Final = 20
#: What a child sees when ``inherit_env`` is off.
_SAFE_ENV: Final = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP",
    "SYSTEMROOT", "COMSPEC", "PATHEXT", "APPDATA", "USERPROFILE",
)  # fmt: skip


def _kill_quietly(process: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError, RuntimeError, OSError):
        if process.returncode is None:
            process.kill()


class ProcessTransport(McpTransport):
    """Run ``source.command`` and exchange JSON lines with it."""

    def __init__(self, source: McpProcessSource, *, max_message_bytes: int) -> None:
        super().__init__()
        self._source = source
        self._limit = max_message_bytes
        self._process: asyncio.subprocess.Process | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
        self._closing = False
        self._finalizer: weakref.finalize[Any, Any] | None = None

    def _environment(self) -> dict[str, str]:
        if self._source.inherit_env:
            env = dict(os.environ)
        else:
            env = {key: os.environ[key] for key in _SAFE_ENV if key in os.environ}
        env.update(self._source.env or {})
        return env

    async def start(self) -> None:
        source = self._source
        try:
            process = await asyncio.create_subprocess_exec(  # configured executable, not shell
                source.command,
                *source.args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=source.work_dir,
                env=self._environment(),
                limit=self._limit,
            )
        except OSError as error:
            raise McpTransportError(
                f"cannot start MCP server {source.command!r}: {error}"
            ) from error
        self._process = process
        self._finalizer = weakref.finalize(self, _kill_quietly, process)
        stderr_task = asyncio.create_task(self._drain_stderr(process))
        self._stderr_task = stderr_task
        self._tasks = [
            asyncio.create_task(self._read_stdout(process)),
            stderr_task,
        ]

    async def _read_stdout(self, process: asyncio.subprocess.Process) -> None:
        reason: BaseException | None = None
        stdout = process.stdout
        assert stdout is not None  # noqa: S101  # PIPE was requested
        try:
            while line := await stdout.readline():
                text = line.strip()
                if not text:
                    continue
                try:
                    message = json.loads(text)
                except ValueError:
                    _LOGGER.debug("MCP server printed a non-JSON line: %.200r", text)
                    continue
                if isinstance(message, dict | list):
                    self._deliver(message)
        except ValueError as error:  # a line longer than the limit
            reason = McpProtocolError(f"message from the server exceeds {self._limit} bytes")
            reason.__cause__ = error
        finally:
            if isinstance(reason, McpProtocolError) and not self._closing:
                self._closing = True
                with contextlib.suppress(OSError, RuntimeError):
                    if process.stdin is not None:
                        process.stdin.close()
                await self._stop(process)
                if self._finalizer is not None:
                    self._finalizer.detach()
            elif reason is None and not self._closing:
                reason = await self._exit_reason(process)
            self._closed(reason)

    async def _exit_reason(self, process: asyncio.subprocess.Process) -> McpConnectionClosedError:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(_GRACE_SECS):
                await process.wait()
        if self._stderr_task is not None and not self._stderr_task.done():
            with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                async with asyncio.timeout(0.5):
                    await asyncio.shield(self._stderr_task)
        tail = " | ".join(self._stderr_tail)
        detail = f"; stderr: {tail}" if tail else ""
        return McpConnectionClosedError(
            f"MCP server process ended (exit code {process.returncode}){detail}"
        )

    async def _drain_stderr(self, process: asyncio.subprocess.Process) -> None:
        stderr = process.stderr
        assert stderr is not None  # noqa: S101
        pending = ""
        while chunk := await stderr.read(65536):
            pending += chunk.decode("utf-8", errors="replace")
            *lines, pending = pending.split("\n")
            for line in lines:
                if line.strip():
                    self._stderr_tail.append(line.strip()[:500])
                    _LOGGER.debug("MCP server stderr: %s", line.strip())
            pending = pending[-4096:]

    async def send(self, message: Mapping[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or self._closing or process.stdin.is_closing():
            raise McpConnectionClosedError("MCP server process is not running")
        data = (json.dumps(message, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
        async with self._write_lock:
            if self._closing or process.stdin.is_closing():
                raise McpConnectionClosedError("MCP server process is not running")
            try:
                process.stdin.write(data)
                await process.stdin.drain()
            except (OSError, RuntimeError) as error:
                raise McpConnectionClosedError("MCP server closed its stdin") from error

    async def close(self) -> None:
        process = self._process
        if process is None or self._closing:
            return
        self._closing = True
        async with self._write_lock:
            with contextlib.suppress(OSError, RuntimeError):
                if process.stdin is not None:
                    process.stdin.close()
        await self._stop(process)
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._finalizer is not None:
            self._finalizer.detach()
        self._closed(None)

    @staticmethod
    async def _stop(process: asyncio.subprocess.Process) -> None:
        for stop in (None, process.terminate, process.kill):
            if stop is not None:
                with contextlib.suppress(ProcessLookupError):
                    stop()
            try:
                async with asyncio.timeout(_GRACE_SECS):
                    await process.wait()
            except TimeoutError:
                continue
            return
