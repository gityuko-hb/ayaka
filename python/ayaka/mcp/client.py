"""The MCP client: many servers, one tool registry, bounded concurrency.

Core operational properties:

* **Parallel start-up.** Servers connect, initialize and list tools concurrently, so start-up costs
  the slowest server rather than the sum. One failing server does not abort the rest unless it is
  marked ``required`` or ``fail_fast`` is set; each failure is recorded in :meth:`McpClient.status`.
* **Atomic registry swaps.** Every change (connect, refresh, add, remove) updates per-server tool
  lists and rebuilds an immutable :class:`~ayaka.mcp.registry.ToolRegistry`, swapped in with one
  assignment so concurrent calls never observe a half-built or empty registry.
* **Two-level concurrency.** A call acquires its server's slot first and the global slot second,
  preventing calls queued behind a saturated server from starving healthy servers.
* **Reconnect on demand.** A dropped connection is re-established by the next call, single-flight
  per server, with exponential backoff. Calls are never replayed automatically because tools need
  not be idempotent.
* **Live tool lists.** ``notifications/tools/list_changed`` refreshes that server's tools; bursts
  coalesce into one follow-up refresh after the running one.
* **Parallel fan-out.** :meth:`~McpClient.call_tools`, :meth:`~McpClient.ping_all` and
  :meth:`~McpClient.list_all_resources` run concurrently on a single event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import math
import time
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING, Any, Self

from ayaka.core.errors import InvalidRequestError
from ayaka.mcp.connection import open_connection
from ayaka.mcp.errors import McpConnectionClosedError, McpError, McpToolNotFoundError
from ayaka.mcp.registry import ToolRegistry
from ayaka.mcp.tools import (
    ToolBinding,
    ToolCallContext,
    ToolKind,
    ToolMetadata,
    ToolOutput,
    ToolSource,
    authorize,
    tool_output_from_result,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import TracebackType

    from ayaka.mcp.config import McpClientConfig, McpServerConfig
    from ayaka.mcp.ports import ConnectionFactory, McpServerConnection, ToolsChangedCallback
    from ayaka.mcp.registry import RegisteredTool
    from ayaka.mcp.types import McpResource, McpResourceContents, McpToolInfo, McpToolResult

__all__ = ["McpClient", "McpServerState", "McpServerStatus"]

_LOGGER = logging.getLogger(__name__)


class McpServerState(StrEnum):
    """Where one configured server stands."""

    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    FAILED = "failed"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True)
class McpServerStatus:
    """A snapshot of one server for health displays."""

    server_id: str
    name: str
    state: McpServerState
    tool_count: int
    error: str | None = None


@dataclass(slots=True)
class _Backoff:
    delay: float
    not_before: float = 0.0


class McpClient:
    """Connects to the configured MCP servers and runs their tools.

    Use it as an async context manager (``async with McpClient(config) as client``) or call
    :meth:`initialize` and :meth:`shutdown` yourself.

    Args:
        config: Servers and policies.
        connection_factory: Builds a connection for a server; defaults to a real transport. Tests
            pass their own.
        clock: Monotonic seconds, for the reconnect backoff.
    """

    def __init__(
        self,
        config: McpClientConfig,
        *,
        connection_factory: ConnectionFactory | None = None,
        clock: Any = time.monotonic,
    ) -> None:
        self._base = config
        self._configs: dict[str, McpServerConfig] = {s.id: s for s in config.servers}
        self._factory = connection_factory or self._open_default
        self._clock = clock
        self._connections: dict[str, McpServerConnection] = {}
        self._server_tools: dict[str, tuple[McpToolInfo, ...]] = {}
        self._failures: dict[str, str] = {}
        self._registry = ToolRegistry(())
        self._global_slots = asyncio.Semaphore(config.max_concurrent_calls)
        self._server_slots: dict[str, asyncio.Semaphore] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._backoff: dict[str, _Backoff] = {}
        self._refreshing: dict[str, asyncio.Task[None]] = {}
        self._stale: set[str] = set()

    async def __aenter__(self) -> Self:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.shutdown()

    # --- introspection ----------------------------------------------------------------------

    @property
    def config(self) -> McpClientConfig:
        """The configuration, including servers added or removed at run time."""
        return dataclasses.replace(self._base, servers=tuple(self._configs.values()))

    @property
    def registry(self) -> ToolRegistry:
        """The current tool registry (an immutable snapshot)."""
        return self._registry

    def server(self, server_id: str) -> McpServerConnection | None:
        """The live connection for ``server_id``, if connected."""
        return self._connections.get(server_id)

    def server_ids(self) -> list[str]:
        """Ids of the connected servers, in configuration order."""
        return [sid for sid in self._configs if sid in self._connections]

    def server_count(self) -> int:
        """Number of connected servers."""
        return len(self._connections)

    def is_connected(self, server_id: str) -> bool:
        """Whether ``server_id`` has a connection that is still open."""
        connection = self._connections.get(server_id)
        return connection is not None and connection.is_open

    def tool_count(self) -> int:
        """Number of registered tools."""
        return len(self._registry)

    def has_tool(self, name: str) -> bool:
        """Whether a tool is exposed under ``name``."""
        return name in self._registry

    def get_tool(self, name: str) -> RegisteredTool | None:
        """The registered tool exposed as ``name``."""
        return self._registry.get(name)

    def status(self) -> list[McpServerStatus]:
        """One entry per configured server."""
        result: list[McpServerStatus] = []
        for server_id, cfg in self._configs.items():
            if not cfg.enabled:
                state = McpServerState.DISABLED
            elif server_id in self._failures:
                state = McpServerState.FAILED
            elif self.is_connected(server_id):
                state = McpServerState.CONNECTED
            else:
                state = McpServerState.DISCONNECTED
            result.append(
                McpServerStatus(
                    server_id,
                    cfg.name or server_id,
                    state,
                    len(self._server_tools.get(server_id, ())),
                    self._failures.get(server_id),
                )
            )
        return result

    # --- lifecycle --------------------------------------------------------------------------

    async def initialize(self) -> None:
        """Connect to every enabled server, in parallel, and register their tools.

        Raises:
            McpError: A ``required`` server (or any server with ``fail_fast``) failed; everything
                already connected is closed first.
        """
        pending = [s for s in self._configs.values() if s.enabled and s.id not in self._connections]
        try:
            results = await asyncio.gather(
                *(self._connect(server) for server in pending), return_exceptions=True
            )
        except BaseException:
            await self.shutdown()
            raise
        fatal: dict[str, str] = {}
        for server, outcome in zip(pending, results, strict=True):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    await self.shutdown()
                    raise outcome
                self._failures[server.id] = str(outcome)
                _LOGGER.warning("MCP server %r is unavailable: %s", server.id, outcome)
                if server.required or self._base.fail_fast:
                    fatal[server.id] = str(outcome)
        if fatal:
            await self.shutdown()
            raise McpError(
                f"required MCP server(s) failed to start: {', '.join(sorted(fatal))}",
                context={"failures": fatal},
            )
        self._rebuild()

    async def shutdown(self) -> None:
        """Close every connection and clear the registry. Safe to call twice."""
        tasks = list(self._refreshing.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        connections = list(self._connections.values())
        self._connections.clear()
        self._server_tools.clear()
        self._registry = ToolRegistry(())
        await asyncio.gather(*(self._close(c) for c in connections))

    @staticmethod
    async def _close(connection: McpServerConnection) -> None:
        with contextlib.suppress(Exception):
            await connection.close()

    async def _open_default(
        self, config: McpServerConfig, on_tools_changed: ToolsChangedCallback
    ) -> McpServerConnection:
        return await open_connection(
            config,
            max_message_bytes=self._base.max_message_bytes,
            connect_timeout=self._base.connect_timeout_secs,
            on_tools_changed=on_tools_changed,
        )

    async def _connect(self, server: McpServerConfig) -> None:
        """Connect (and list tools when auto-registering); state changes only on full success."""
        connection = await self._factory(server, self._on_tools_changed)
        try:
            tools = await connection.list_tools() if self._base.auto_register_tools else ()
        except BaseException:
            await self._close(connection)
            raise
        previous = self._connections.get(server.id)
        self._connections[server.id] = connection
        self._server_tools[server.id] = tools
        self._failures.pop(server.id, None)
        if previous is not None and previous is not connection:
            await self._close(previous)

    def _rebuild(self) -> None:
        entries = [
            (cfg, self._server_tools.get(sid, ()))
            for sid, cfg in self._configs.items()
            if sid in self._connections
        ]
        registry = ToolRegistry.build(entries)
        for conflict in registry.conflicts:
            _LOGGER.warning(
                "MCP tool %r from %r is hidden: %r already exposes that name",
                conflict.dropped_tool, conflict.dropped_server_id, conflict.kept_server_id,
            )  # fmt: skip
        self._registry = registry

    # --- server management ------------------------------------------------------------------

    async def add_server(self, config: McpServerConfig) -> None:
        """Add a server at run time and connect to it."""
        if config.id in self._configs:
            raise McpError(f"Server already exists: {config.id}")
        self._configs[config.id] = config
        try:
            if config.enabled:
                await self._connect(config)
        except BaseException:
            del self._configs[config.id]
            raise
        self._rebuild()

    async def remove_server(self, server_id: str) -> None:
        """Disconnect a server and forget its configuration."""
        task = self._refreshing.pop(server_id, None)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._stale.discard(server_id)
        await self._drop(server_id)
        self._configs.pop(server_id, None)
        self._failures.pop(server_id, None)
        self._server_slots.pop(server_id, None)
        self._locks.pop(server_id, None)
        self._backoff.pop(server_id, None)

    async def disconnect(self, server_id: str) -> None:
        """Disconnect a server but keep its configuration for :meth:`reconnect`."""
        if server_id not in self._connections:
            raise McpError(f"Server not connected: {server_id}")
        await self._drop(server_id)

    async def _drop(self, server_id: str) -> None:
        connection = self._connections.pop(server_id, None)
        self._server_tools.pop(server_id, None)
        self._rebuild()
        if connection is not None:
            await self._close(connection)

    async def reconnect(self, server_id: str) -> None:
        """Close and re-establish one server's connection, then re-read its tools."""
        if server_id not in self._configs:
            raise McpError(f"Server config not found: {server_id}")
        async with self._locks.setdefault(server_id, asyncio.Lock()):
            config = self._configs.get(server_id)
            if config is None:
                raise McpError(f"Server config not found: {server_id}")
            self._backoff.pop(server_id, None)
            try:
                await self._connect(config)
            except Exception as error:
                self._failures[server_id] = str(error)
                raise
            self._rebuild()

    async def _ready(self, server_id: str) -> McpServerConnection:
        """The open connection; a dropped one is re-established (single-flight, with backoff)."""
        connection = self._connections.get(server_id)
        if connection is None:
            raise McpError(f"Server not connected: {server_id}")
        if connection.is_open:
            return connection
        async with self._locks.setdefault(server_id, asyncio.Lock()):
            current = self._connections.get(server_id)
            if current is None:
                raise McpError(f"Server not connected: {server_id}")
            if current.is_open:
                return current
            backoff = self._backoff.setdefault(
                server_id, _Backoff(self._base.reconnect_backoff_secs)
            )
            wait = backoff.not_before - self._clock()
            if wait > 0:
                raise McpConnectionClosedError(
                    f"MCP server {server_id!r} is down; the next reconnect is in {wait:.1f}s"
                )
            try:
                await self._connect(self._configs[server_id])
            except Exception as error:
                backoff.not_before = self._clock() + backoff.delay
                backoff.delay = min(backoff.delay * 2, self._base.reconnect_backoff_max_secs)
                self._failures[server_id] = str(error)
                raise
            del self._backoff[server_id]
            self._rebuild()
            return self._connections[server_id]

    # --- tools ------------------------------------------------------------------------------

    def _on_tools_changed(self, server_id: str) -> None:
        if not self._base.refresh_on_list_changed:
            return
        if server_id in self._refreshing:
            self._stale.add(server_id)
            return
        task = asyncio.get_running_loop().create_task(self._refresh_until_fresh(server_id))
        self._refreshing[server_id] = task

        def _cleanup(done: asyncio.Task[None], sid: str = server_id) -> None:
            if self._refreshing.get(sid) is done:
                self._refreshing.pop(sid, None)

        task.add_done_callback(_cleanup)

    async def _refresh_until_fresh(self, server_id: str) -> None:
        while True:
            self._stale.discard(server_id)
            try:
                await self._refresh_one(server_id)
            except McpError as error:
                _LOGGER.warning("refreshing tools of %r failed: %s", server_id, error)
            if server_id not in self._stale:
                # Leave the table in the same step as the last check: a notification arriving
                # after this point starts a new task instead of marking a task that is ending.
                self._refreshing.pop(server_id, None)
                return

    async def _refresh_one(self, server_id: str) -> None:
        connection = self._connections.get(server_id)
        if connection is None:
            return
        self._server_tools[server_id] = await connection.list_tools()
        self._rebuild()

    async def refresh_tools(self) -> None:
        """Re-read the tools of every connected server, in parallel.

        A server that fails keeps its previous tools (and is logged); the registry is replaced once,
        atomically.
        """
        ids = list(self._connections)
        outcomes = await asyncio.gather(
            *(self._connections[sid].list_tools() for sid in ids), return_exceptions=True
        )
        for server_id, outcome in zip(ids, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome
                _LOGGER.warning("refreshing tools of %r failed: %s", server_id, outcome)
            else:
                self._server_tools[server_id] = outcome
        self._rebuild()

    def _server_slot(self, server_id: str) -> asyncio.Semaphore:
        slot = self._server_slots.get(server_id)
        if slot is None:
            limit = self._configs[server_id].max_concurrent_calls or self._base.max_concurrent_calls
            slot = self._server_slots[server_id] = asyncio.Semaphore(limit)
        return slot

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout_secs: float | None = None,
    ) -> McpToolResult:
        """Call a tool by its exposed name.

        A tool that runs and fails comes back with ``is_error`` set; only a protocol, transport,
        timeout or lookup failure raises.

        Args:
            name: The exposed name (with prefix).
            arguments: The arguments object.
            timeout_secs: Seconds for the call itself; the server's or client's tool timeout by
                default. Time spent waiting for a concurrency slot does not count.

        Raises:
            McpToolNotFoundError: No such tool.
            McpTimeoutError: The server did not answer in time (it is told to cancel).
            McpTransportError: The connection failed.
        """
        tool = self._registry.get(name)
        if tool is None:
            raise McpToolNotFoundError(f"Tool not found: {name}")
        server_id = tool.info.server_id
        connection = await self._ready(server_id)
        if timeout_secs is not None:
            if not math.isfinite(timeout_secs) or timeout_secs <= 0:
                raise InvalidRequestError(
                    f"timeout_secs must be finite and > 0, got {timeout_secs}"
                )
            limit = timeout_secs
        else:
            limit = self._configs[server_id].tool_timeout_secs or self._base.tool_timeout_secs
        async with self._server_slot(server_id), self._global_slots:
            return await connection.call_tool(tool.info.name, arguments or {}, timeout_secs=limit)

    async def call_tools(
        self, calls: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> list[McpToolResult | McpError]:
        """Run several calls concurrently; one failing call does not cancel the others."""
        outcomes = await asyncio.gather(
            *(self.call_tool(name, args) for name, args in calls), return_exceptions=True
        )
        results: list[McpToolResult | McpError] = []
        for outcome in outcomes:
            if isinstance(outcome, BaseException) and not isinstance(outcome, McpError):
                raise outcome
            results.append(outcome)
        return results

    def tool_bindings(self) -> dict[str, ToolBinding]:
        """The tools as :class:`ToolBinding`\\ s, sorted by name, ready for an agent loop."""
        return {
            tool.name: ToolBinding(
                schema=tool.schema,
                description=tool.description,
                source=ToolSource.MCP,
                strict=tool.strict,
                call=partial(self._invoke, tool.name),
            )
            for tool in self._registry
        }

    async def _invoke(
        self, name: str, raw_arguments: str, context: ToolCallContext | None
    ) -> ToolOutput:
        arguments = _parse_arguments(raw_arguments)
        await authorize(context, ToolMetadata(ToolSource.MCP, ToolKind.EXTERNAL, name), arguments)
        result = await self.call_tool(name, arguments)
        return tool_output_from_result(result, max_chars=self._base.max_result_chars)

    # --- health and resources ---------------------------------------------------------------

    async def ping_all(self) -> dict[str, McpError | None]:
        """Ping every connected server in parallel; ``None`` means healthy."""
        ids = list(self._connections)
        outcomes = await asyncio.gather(
            *(self._connections[sid].ping() for sid in ids), return_exceptions=True
        )
        report: dict[str, McpError | None] = {}
        for server_id, outcome in zip(ids, outcomes, strict=True):
            if isinstance(outcome, BaseException) and not isinstance(outcome, McpError):
                raise outcome
            report[server_id] = outcome if isinstance(outcome, McpError) else None
        return report

    async def list_all_resources(self) -> list[tuple[str, McpResource]]:
        """Resources of every connected server, in order; failing servers are skipped."""
        ids = self.server_ids()
        outcomes = await asyncio.gather(
            *(self._connections[sid].list_resources() for sid in ids), return_exceptions=True
        )
        found: list[tuple[str, McpResource]] = []
        for server_id, outcome in zip(ids, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome
                _LOGGER.warning("listing resources of %r failed: %s", server_id, outcome)
                continue
            found.extend((server_id, resource) for resource in outcome)
        return found

    async def read_resource(self, server_id: str, uri: str) -> tuple[McpResourceContents, ...]:
        """Read a resource from one server."""
        return await (await self._ready(server_id)).read_resource(uri)


def _parse_arguments(raw: str | Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(raw, str):
        return raw
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError as error:
        raise InvalidRequestError(f"tool arguments are not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise InvalidRequestError("tool arguments must be a JSON object")
    return parsed  # pyright: ignore[reportUnknownVariableType]
