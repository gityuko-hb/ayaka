"""One initialized MCP connection: handshake, paged listing, tool calls, resources.

:class:`McpConnection` layers MCP protocol methods over any
:class:`~ayaka.mcp.transports.base.McpTransport`:

* negotiates protocol revision against :data:`~ayaka.mcp.types.SUPPORTED_PROTOCOL_VERSIONS`
  and sends ``notifications/initialized``;
* follows ``nextCursor`` across pages in ``tools/list`` and ``resources/list``, rejecting repeated
  cursors;
* skips ``tools/list`` and ``resources/list`` when the server did not declare those capabilities;
* reads every part of a ``resources/read`` response;
* forwards ``notifications/tools/list_changed`` to the client's callback.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Final

from ayaka.__version__ import __version__
from ayaka.mcp.errors import McpProtocolError, McpTimeoutError
from ayaka.mcp.jsonrpc import JsonRpcSession
from ayaka.mcp.transports.factory import build_transport
from ayaka.mcp.types import (
    PROTOCOL_VERSION_LATEST,
    SUPPORTED_PROTOCOL_VERSIONS,
    McpInitResult,
    as_object,
    parse_init_result,
    parse_resource_contents,
    parse_resources,
    parse_tool_infos,
    parse_tool_result,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ayaka.mcp.config import McpServerConfig
    from ayaka.mcp.ports import ToolsChangedCallback
    from ayaka.mcp.transports.base import McpTransport
    from ayaka.mcp.types import McpResource, McpResourceContents, McpToolInfo, McpToolResult

__all__ = ["McpConnection", "open_connection"]

_LOGGER = logging.getLogger(__name__)
_MAX_PAGES: Final = 1000
_DEFAULT_REQUEST_SECS: Final = 30.0


class McpConnection:
    """An initialized connection; build it with :func:`open_connection`."""

    def __init__(
        self,
        config: McpServerConfig,
        transport: McpTransport,
        *,
        request_timeout: float,
        on_tools_changed: ToolsChangedCallback | None = None,
    ) -> None:
        self._config = config
        self._transport = transport
        self._on_tools_changed = on_tools_changed
        self._session = JsonRpcSession(
            transport, default_timeout=request_timeout, on_notification=self._notification
        )
        self._init: McpInitResult | None = None

    @property
    def server_id(self) -> str:
        """The configured id."""
        return self._config.id

    @property
    def server_name(self) -> str:
        """The configured display name."""
        return self._config.name or self._config.id

    @property
    def is_open(self) -> bool:
        """False once the transport has ended."""
        return not self._session.is_closed

    @property
    def init_result(self) -> McpInitResult:
        """What the server answered to ``initialize``."""
        if self._init is None:
            raise McpProtocolError("connection is not initialized")
        return self._init

    # --- lifecycle --------------------------------------------------------------------------

    async def connect(self, *, timeout_secs: float) -> None:
        """Open the transport and run ``initialize`` within ``timeout_secs`` seconds."""
        try:
            async with asyncio.timeout(timeout_secs):
                await self._session.start()
                await self._initialize()
        except BaseException as error:
            await self._session.close()
            if isinstance(error, TimeoutError):
                raise McpTimeoutError(
                    f"connecting to MCP server {self.server_id!r} timed out after {timeout_secs:g}s"
                ) from None
            raise

    async def _initialize(self) -> None:
        params = {
            "protocolVersion": PROTOCOL_VERSION_LATEST,
            "capabilities": {},
            "clientInfo": {"name": "ayaka", "version": __version__},
        }
        result = await self._session.request("initialize", params, cancellable=False)
        init = parse_init_result(result)
        if init.protocol_version not in SUPPORTED_PROTOCOL_VERSIONS:
            raise McpProtocolError(
                f"server {self.server_id!r} chose protocol revision {init.protocol_version!r}; "
                f"this client speaks {', '.join(SUPPORTED_PROTOCOL_VERSIONS)}"
            )
        self._init = init
        self._transport.set_protocol_version(init.protocol_version)
        await self._session.notify("notifications/initialized")

    async def close(self) -> None:
        """Close the connection; idempotent."""
        await self._session.close()

    def _notification(self, method: str, params: Mapping[str, Any]) -> None:
        if method == "notifications/tools/list_changed":
            if self._on_tools_changed is not None:
                self._on_tools_changed(self.server_id)
        elif method == "notifications/message":
            _LOGGER.debug("MCP %s log: %s", self.server_id, params.get("data"))

    # --- requests ---------------------------------------------------------------------------

    async def _paged(self, method: str) -> list[Mapping[str, Any]]:
        pages: list[Mapping[str, Any]] = []
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(_MAX_PAGES):
            params = {"cursor": cursor} if cursor else None
            page = as_object(await self._session.request(method, params), f"{method} result")
            pages.append(page)
            cursor = page.get("nextCursor") if isinstance(page.get("nextCursor"), str) else None
            if not cursor:
                return pages
            if cursor in seen:
                raise McpProtocolError(f"{method}: the server repeated cursor {cursor!r}")
            seen.add(cursor)
        raise McpProtocolError(f"{method}: more than {_MAX_PAGES} pages")

    async def list_tools(self) -> tuple[McpToolInfo, ...]:
        """All tools, across pages; empty when the server has no ``tools`` capability."""
        if not self.init_result.capabilities.tools:
            return ()
        tools: list[McpToolInfo] = []
        for page in await self._paged("tools/list"):
            tools.extend(parse_tool_infos(page, self.server_id, self.server_name)[0])
        return tuple(tools)

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any], *, timeout_secs: float | None = None
    ) -> McpToolResult:
        """Run a tool; the server's own ``isError`` verdict is returned, not raised."""
        result = await self._session.request(
            "tools/call", {"name": name, "arguments": dict(arguments)}, timeout_secs=timeout_secs
        )
        return parse_tool_result(result)

    async def list_resources(self) -> tuple[McpResource, ...]:
        """All resources, across pages; empty when the server has no ``resources`` capability."""
        if not self.init_result.capabilities.resources:
            return ()
        resources: list[McpResource] = []
        for page in await self._paged("resources/list"):
            resources.extend(parse_resources(page)[0])
        return tuple(resources)

    async def read_resource(self, uri: str) -> tuple[McpResourceContents, ...]:
        """Every part of the resource at ``uri``."""
        result = await self._session.request("resources/read", {"uri": uri})
        return parse_resource_contents(as_object(result, "resources/read result"))

    async def ping(self) -> None:
        """Round-trip a ``ping``."""
        await self._session.request("ping")


async def open_connection(
    config: McpServerConfig,
    *,
    max_message_bytes: int,
    connect_timeout: float,
    on_tools_changed: ToolsChangedCallback | None = None,
) -> McpConnection:
    """Build the transport for ``config``, connect, initialize, and return the connection.

    Raises:
        CapabilityError: The transport needs ``aiohttp`` and it is not installed.
        McpError: The server could not be reached or refused the handshake.
    """
    transport = build_transport(config, max_message_bytes=max_message_bytes)
    request_timeout = getattr(config.source, "timeout_secs", None) or _DEFAULT_REQUEST_SECS
    connection = McpConnection(
        config, transport, request_timeout=request_timeout, on_tools_changed=on_tools_changed
    )
    await connection.connect(timeout_secs=connect_timeout)
    return connection
