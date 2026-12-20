"""End-to-end integration tests: ``ayaka.mcp.McpClient`` talking to Ayaka's local MCP server."""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING

import pytest

from ayaka.entrypoints.mcp.policy import McpAccessPolicy
from ayaka.entrypoints.mcp.protocol import PERMISSION_DENIED
from ayaka.entrypoints.mcp.server import McpServer
from ayaka.entrypoints.mcp.tools import McpServerContext, build_default_tools
from ayaka.mcp.client import McpClient
from ayaka.mcp.config import (
    McpClientConfig,
    McpHttpSource,
    McpProcessSource,
    McpServerConfig,
)
from ayaka.mcp.errors import McpError, McpServerError

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration


def test_mcp_client_calls_ayaka_mcp_stdio_and_respects_read_only_default() -> None:
    """Real ``ayaka mcp`` subprocess over stdio (standard library only, no aiohttp)."""
    source = McpProcessSource(
        command=sys.executable,
        args=(
            "-c",
            "from ayaka.entrypoints.cli.command import main; raise SystemExit(main(['mcp']))",
        ),
    )
    cfg = McpClientConfig(
        servers=(McpServerConfig(id="ayaka", name="Ayaka", source=source),),
        connect_timeout_secs=15.0,
    )

    async def run() -> None:
        async with McpClient(cfg) as client:
            assert client.registry.names == (
                "ayaka_bench",
                "ayaka_connect",
                "ayaka_doctor",
                "ayaka_plan",
                "ayaka_status",
                "ayaka_stop",
            )
            doc = await client.call_tool("ayaka_doctor", {})
            assert doc.is_error is False
            assert doc.structured is not None
            assert "checks" in doc.structured

            shown = await client.call_tool("ayaka_connect", {"tool": "claude-code", "mode": "show"})
            assert shown.is_error is False
            assert shown.structured is not None
            assert shown.structured["tool"] == "claude-code"

            with pytest.raises(McpServerError) as stop_err:
                await client.call_tool("ayaka_stop", {})
            assert stop_err.value.rpc_code == PERMISSION_DENIED

            with pytest.raises(McpServerError) as write_err:
                await client.call_tool("ayaka_connect", {"tool": "claude-code", "mode": "write"})
            assert write_err.value.rpc_code == PERMISSION_DENIED

    asyncio.run(run())


def test_mcp_client_calls_all_six_tools_over_loopback_http_with_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ``McpClient`` over Streamable HTTP against ``McpHttpBridge`` exercising all 6 tools."""
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from ayaka.entrypoints.mcp.http import McpHttpBridge

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    stop_event = asyncio.Event()
    context = McpServerContext(
        stop_event=stop_event,
        server_url="http://127.0.0.1:8000",
        api_key="client-secret",
        admin_api_key="admin-secret",
        plan_runner=lambda args: {"fits": True, "model": args["model"]},
        doctor_runner=lambda min_disk: {"ok": True, "min_disk_gib": min_disk, "checks": []},
        bench_runner=lambda args: {"valid": True, "model": args["model"], "quick": True},
        status_fetcher=lambda url, _key: {"reachable": True, "url": url, "models": ["tiny"]},
        connect_check_runner=lambda _rec, srv, _to: {
            "tool": "claude-code",
            "ok": True,
            "url": srv.base_url,
        },
    )
    policy = McpAccessPolicy(
        transport="http",
        allow_write=True,
        api_key="client-secret",
        admin_api_key="admin-secret",
    )
    mcp_server = McpServer(build_default_tools(context), policy=policy)
    bridge = McpHttpBridge(mcp_server)

    async def run() -> None:
        app = web.Application()
        bridge.mount(app)
        server = TestServer(app)
        await server.start_server()
        url = str(server.make_url("/mcp"))
        try:
            # Unauthenticated client is rejected with HTTP 401
            unauth_cfg = McpClientConfig(
                servers=(
                    McpServerConfig(id="unauth", source=McpHttpSource(url=url), required=True),
                ),
            )
            with pytest.raises(McpError) as unauth_err:
                async with McpClient(unauth_cfg):
                    pass
            failures = unauth_err.value.context["failures"]
            assert isinstance(failures, dict)
            assert "HTTP 401" in str(failures["unauth"])

            # Read-only key client can call read tools, cannot call stop/bench/connect(write)
            ro_cfg = McpClientConfig(
                servers=(
                    McpServerConfig(
                        id="ayaka",
                        source=McpHttpSource(url=url),
                        bearer_token="client-secret",
                        required=True,
                    ),
                ),
            )
            async with McpClient(ro_cfg) as ro_client:
                plan_res = await ro_client.call_tool("ayaka_plan", {"model": "tiny"})
                assert plan_res.structured == {"fits": True, "model": "tiny"}

                doc_res = await ro_client.call_tool("ayaka_doctor", {})
                assert doc_res.structured is not None
                assert doc_res.structured["ok"] is True

                status_res = await ro_client.call_tool("ayaka_status", {})
                assert status_res.structured is not None
                assert status_res.structured["reachable"] is True

                check_res = await ro_client.call_tool(
                    "ayaka_connect", {"tool": "claude-code", "mode": "check"}
                )
                assert check_res.structured is not None
                assert check_res.structured["ok"] is True

                with pytest.raises(McpServerError) as denied_stop:
                    await ro_client.call_tool("ayaka_stop", {})
                assert denied_stop.value.rpc_code == PERMISSION_DENIED
                assert not stop_event.is_set()

            # Admin-authorized client calls bench, connect(write), and stop cleanly
            admin_cfg = McpClientConfig(
                servers=(
                    McpServerConfig(
                        id="ayaka",
                        source=McpHttpSource(
                            url=url,
                            headers={"x-admin-api-key": "admin-secret"},
                        ),
                        bearer_token="client-secret",
                        required=True,
                    ),
                ),
            )
            async with McpClient(admin_cfg) as admin_client:
                bench_res = await admin_client.call_tool("ayaka_bench", {"model": "tiny"})
                assert bench_res.is_error is False
                assert bench_res.structured is not None
                assert bench_res.structured["valid"] is True

                write_res = await admin_client.call_tool(
                    "ayaka_connect",
                    {"tool": "claude-code", "mode": "write", "create_dirs": True},
                )
                assert write_res.is_error is False
                assert write_res.structured is not None
                assert write_res.structured["written"] is True
                assert "client-secret" not in write_res.render()
                assert (tmp_path / "claude" / "settings.json").is_file()

                stop_res = await admin_client.call_tool("ayaka_stop", {})
                assert stop_res.is_error is False
                assert stop_res.structured == {"stopping": True, "mode": "graceful_drain"}
                assert stop_event.is_set()
        finally:
            await server.close()

    asyncio.run(run())
