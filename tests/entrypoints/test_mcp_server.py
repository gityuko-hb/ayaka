"""Unit and security tests for Ayaka's built-in local MCP server."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.server import ServerConfig
from ayaka.core.errors import CapacityError, ConfigError
from ayaka.entrypoints.cli._info import config_rows
from ayaka.entrypoints.cli._settings import flag_values, server_config
from ayaka.entrypoints.cli.command import _parser  # pyright: ignore[reportPrivateUsage]
from ayaka.entrypoints.mcp.policy import (
    McpAccessPolicy,
    ToolAccessLevel,
    is_allowed_origin,
    is_loopback_address,
)
from ayaka.entrypoints.mcp.protocol import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    PERMISSION_DENIED,
)
from ayaka.entrypoints.mcp.server import McpServer
from ayaka.entrypoints.mcp.stdio import run_stdio_server
from ayaka.entrypoints.mcp.tools import McpServerContext, build_default_tools
from ayaka.mcp.errors import McpPermissionError

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _rpc(method: str, params: dict[str, Any] | None = None, req_id: int = 1) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}


class TestMcpAccessPolicy:
    @pytest.mark.parametrize(
        ("host", "expected"),
        [
            ("localhost", True),
            ("127.0.0.1", True),
            ("127.0.1.1", True),
            ("::1", True),
            ("[::1]", True),
            ("::ffff:127.0.0.1", True),
            ("0.0.0.0", False),  # noqa: S104
            ("192.168.1.10", False),
            ("example.com", False),
            ("", False),
            (None, False),
        ],
    )
    def test_loopback_detection(self, host: str | None, expected: bool) -> None:
        assert is_loopback_address(host) is expected

    def test_origin_validation_blocks_untrusted_browser_origins(self) -> None:
        assert is_allowed_origin("http://127.0.0.1:8000", ())
        assert is_allowed_origin("http://localhost:3000", ())
        assert is_allowed_origin("http://[::1]:8000", ())
        assert not is_allowed_origin("https://evil.example", ())
        assert is_allowed_origin("https://trusted.example", ("https://trusted.example",))

    def test_http_policy_rejects_untrusted_origin_and_unauthenticated_remote(self) -> None:
        policy = McpAccessPolicy(transport="http", allow_write=False)
        policy.authorize_http_request({"Host": "127.0.0.1:8000"}, remote_is_loopback=True)

        with pytest.raises(McpPermissionError) as origin_err:
            policy.authorize_http_request(
                {"Origin": "https://evil.example"}, remote_is_loopback=True
            )
        assert origin_err.value.context["http_status"] == 403

        with pytest.raises(McpPermissionError) as remote_err:
            policy.authorize_http_request({}, remote_is_loopback=False)
        assert remote_err.value.context["http_status"] == 403

    def test_http_policy_enforces_api_key_and_admin_key_separation(self) -> None:
        policy = McpAccessPolicy(
            transport="http",
            allow_write=True,
            api_key="read-secret",
            admin_api_key="admin-secret",
        )
        assert "read-secret" not in repr(policy)
        assert "admin-secret" not in repr(policy)

        # Missing or wrong API key rejected with 401
        with pytest.raises(McpPermissionError) as missing:
            policy.authorize_http_request({}, remote_is_loopback=True)
        assert missing.value.context["http_status"] == 401

        # Regular API key passes HTTP request auth and READ tools, but NOT WRITE_CONTROL tools
        read_headers = {"Authorization": "Bearer read-secret"}
        policy.authorize_http_request(read_headers, remote_is_loopback=True)
        policy.authorize_tool("status", ToolAccessLevel.READ, read_headers)
        with pytest.raises(McpPermissionError) as denied_write:
            policy.authorize_tool("stop", ToolAccessLevel.WRITE_CONTROL, read_headers)
        assert denied_write.value.context["http_status"] == 401

        # Admin key passes both HTTP auth and WRITE_CONTROL tools
        admin_headers = {"x-api-key": "read-secret", "x-admin-api-key": "admin-secret"}
        policy.authorize_http_request(admin_headers, remote_is_loopback=True)
        policy.authorize_tool("stop", ToolAccessLevel.WRITE_CONTROL, admin_headers)

    def test_write_tools_fail_closed_when_disabled_or_missing_admin_key(self) -> None:
        read_only = McpAccessPolicy(transport="stdio", allow_write=False)
        with pytest.raises(McpPermissionError):
            read_only.authorize_tool("stop", ToolAccessLevel.WRITE_CONTROL)

        http_no_admin = McpAccessPolicy(transport="http", allow_write=True, admin_api_key=None)
        with pytest.raises(McpPermissionError):
            http_no_admin.authorize_tool("stop", ToolAccessLevel.WRITE_CONTROL, {})


class TestMcpServerProtocolAndTools:
    def test_importing_entrypoint_mcp_loads_neither_aiohttp_nor_torch(self) -> None:
        code = (
            "import sys, ayaka, ayaka.entrypoints.mcp; "
            "assert 'aiohttp' not in sys.modules; "
            "assert 'torch' not in sys.modules"
        )
        result = subprocess.run(  # noqa: S603  # fixed interpreter and literal probe
            [sys.executable, "-c", code], check=False, capture_output=True
        )
        assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")

    def test_initialize_list_ping_and_errors(self) -> None:
        server = McpServer(
            build_default_tools(McpServerContext()),
            policy=McpAccessPolicy(transport="stdio", allow_write=False),
        )

        async def run() -> None:
            init = await server.handle_message(
                _rpc("initialize", {"protocolVersion": "2025-03-26"})
            )
            assert init is not None
            assert init["result"]["protocolVersion"] == "2025-03-26"
            assert init["result"]["serverInfo"]["name"] == "ayaka"

            notif = await server.handle_message(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            )
            assert notif is None

            listed = await server.handle_message(_rpc("tools/list"))
            assert listed is not None
            names = [tool["name"] for tool in listed["result"]["tools"]]
            assert names == ["bench", "connect", "doctor", "plan", "status", "stop"]

            pong = await server.handle_message(_rpc("ping"))
            assert pong is not None
            assert pong["result"] == {}

            unknown = await server.handle_message(_rpc("does/not/exist"))
            assert unknown is not None
            assert unknown["error"]["code"] == METHOD_NOT_FOUND

            bad_tool = await server.handle_message(_rpc("tools/call", {"name": "missing"}))
            assert bad_tool is not None
            assert bad_tool["error"]["code"] == INVALID_PARAMS

        asyncio.run(run())

    def test_all_six_tools_and_read_write_separation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
        stopped = asyncio.Event()
        plan_calls: list[dict[str, Any]] = []
        bench_calls: list[dict[str, Any]] = []

        def fake_plan(args: Any) -> dict[str, Any]:
            plan_calls.append(dict(args))
            if args.get("model") == "too-big":
                raise CapacityError("short by 1024 MiB", context={"shortfall_bytes": 1024})
            return {"fits": True, "model": args["model"]}

        def fake_doctor(min_disk_gib: float) -> dict[str, Any]:
            return {"ok": True, "min_disk_gib": min_disk_gib, "checks": []}

        def fake_bench(args: Any) -> dict[str, Any]:
            bench_calls.append(dict(args))
            return {"valid": True, "model": args["model"], "quick": args.get("quick", True)}

        def fake_status(url: str, _key: str | None) -> dict[str, Any]:
            return {"reachable": True, "url": url, "health": {"status": "ready"}, "models": []}

        def fake_check(_record: Any, server: Any, _timeout: float) -> dict[str, Any]:
            return {"tool": "claude-code", "ok": True, "url": server.base_url, "steps": []}

        context = McpServerContext(
            stop_event=stopped,
            server_url="http://127.0.0.1:8000",
            api_key="super-secret-key",
            plan_runner=fake_plan,
            doctor_runner=fake_doctor,
            bench_runner=fake_bench,
            status_fetcher=fake_status,
            connect_check_runner=fake_check,
        )

        # Read-only server blocks write/control tools
        ro_server = McpServer(
            build_default_tools(context),
            policy=McpAccessPolicy(transport="stdio", allow_write=False),
        )
        rw_server = McpServer(
            build_default_tools(context),
            policy=McpAccessPolicy(transport="stdio", allow_write=True),
        )

        async def run() -> None:
            # Read tools succeed in read-only mode
            plan_res = await ro_server.handle_message(
                _rpc("tools/call", {"name": "plan", "arguments": {"model": "tiny"}})
            )
            assert plan_res is not None
            assert plan_res["result"]["isError"] is False
            assert plan_res["result"]["structuredContent"]["fits"] is True

            doc_res = await ro_server.handle_message(
                _rpc("tools/call", {"name": "doctor", "arguments": {"min_disk_gib": 2.0}})
            )
            assert doc_res is not None
            assert doc_res["result"]["structuredContent"]["ok"] is True

            status_res = await ro_server.handle_message(
                _rpc("tools/call", {"name": "status", "arguments": {}})
            )
            assert status_res is not None
            assert "super-secret-key" not in json.dumps(status_res)
            assert status_res["result"]["structuredContent"]["reachable"] is True

            show_res = await ro_server.handle_message(
                _rpc(
                    "tools/call",
                    {"name": "connect", "arguments": {"tool": "claude-code", "mode": "show"}},
                )
            )
            assert show_res is not None
            assert show_res["result"]["isError"] is False
            assert "super-secret-key" not in json.dumps(show_res)

            check_res = await ro_server.handle_message(
                _rpc(
                    "tools/call",
                    {"name": "connect", "arguments": {"tool": "claude-code", "mode": "check"}},
                )
            )
            assert check_res is not None
            assert check_res["result"]["structuredContent"]["ok"] is True

            # Write/control tools refused in read-only mode
            for call in (
                {"name": "stop", "arguments": {}},
                {"name": "bench", "arguments": {"model": "tiny"}},
                {
                    "name": "connect",
                    "arguments": {"tool": "claude-code", "mode": "write", "create_dirs": True},
                },
            ):
                denied = await ro_server.handle_message(_rpc("tools/call", call))
                assert denied is not None
                assert denied["error"]["code"] == PERMISSION_DENIED
            assert not stopped.is_set()

            # Write/control tools succeed when authorized
            write_res = await rw_server.handle_message(
                _rpc(
                    "tools/call",
                    {
                        "name": "connect",
                        "arguments": {"tool": "claude-code", "mode": "write", "create_dirs": True},
                    },
                )
            )
            assert write_res is not None
            assert write_res["result"]["isError"] is False
            assert write_res["result"]["structuredContent"]["written"] is True
            assert "super-secret-key" not in json.dumps(write_res)
            assert (tmp_path / "claude" / "settings.json").is_file()

            bench_res = await rw_server.handle_message(
                _rpc("tools/call", {"name": "bench", "arguments": {"model": "tiny"}})
            )
            assert bench_res is not None
            assert bench_res["result"]["isError"] is False
            assert bench_res["result"]["structuredContent"]["valid"] is True

            stop_res = await rw_server.handle_message(
                _rpc("tools/call", {"name": "stop", "arguments": {}})
            )
            assert stop_res is not None
            assert stop_res["result"]["structuredContent"]["stopping"] is True
            assert stopped.is_set()

        asyncio.run(run())
        assert len(plan_calls) == 1
        assert len(bench_calls) == 1

    def test_stdio_loop_round_trip(self) -> None:
        server = McpServer(
            build_default_tools(McpServerContext()),
            policy=McpAccessPolicy(transport="stdio", allow_write=False),
        )
        incoming = (
            json.dumps(_rpc("initialize", {"protocolVersion": "2025-06-18"}, req_id=1))
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
            + "\n"
            + json.dumps(_rpc("ping", req_id=2))
            + "\n"
        ).encode("utf-8")
        out = io.BytesIO()
        asyncio.run(run_stdio_server(server, stdin=io.BytesIO(incoming), stdout=out))
        lines = [json.loads(line) for line in out.getvalue().decode("utf-8").splitlines() if line]
        assert [item["id"] for item in lines] == [1, 2]
        assert lines[0]["result"]["protocolVersion"] == "2025-06-18"
        assert lines[1]["result"] == {}


class TestServerConfigAndHttpMount:
    def test_server_config_enforces_mcp_security_invariants(self) -> None:
        with pytest.raises(ConfigError, match="mcp_allow_write"):
            ServerConfig(mcp_enabled=False, mcp_allow_write=True)
        with pytest.raises(ConfigError, match="admin-api-key"):
            ServerConfig(mcp_enabled=True, mcp_allow_write=True)
        with pytest.raises(ConfigError, match="non-loopback"):
            ServerConfig(host="0.0.0.0", mcp_enabled=True)  # noqa: S104
        ok = ServerConfig(
            host="0.0.0.0",  # noqa: S104
            mcp_enabled=True,
            mcp_allow_write=True,
            admin_api_key="adm-secret",
        )
        assert ok.mcp_enabled is True
        assert ok.mcp_allow_write is True

    def test_cli_flags_and_config_show_redact_admin_key(self) -> None:
        args = _parser().parse_args(
            ["serve", "model", "--mcp", "--mcp-allow-write", "--admin-api-key", "top-secret"]
        )
        cfg = server_config(args)
        assert cfg.mcp_enabled is True
        assert cfg.mcp_allow_write is True
        assert cfg.admin_api_key == "top-secret"
        rows = {name: val for name, val, _src in config_rows(flag_values(args), {}, None)}
        assert rows["admin_api_key"] == "set"
        assert "top-secret" not in str(rows)

    def test_http_app_only_mounts_mcp_when_enabled_and_enforces_origin_and_admin_key(self) -> None:
        pytest.importorskip("aiohttp")
        from aiohttp.test_utils import TestClient, TestServer

        from ayaka.entrypoints.server.http import create_app
        from ayaka.entrypoints.server.serving import Serving

        async def run() -> None:
            # Default: --mcp off -> 404
            serving_off = Serving(ServerConfig(), model_name="tiny")
            async with TestClient(TestServer(create_app(serving_off))) as client:
                resp = await client.post("/mcp", json=_rpc("ping"))
                assert resp.status == 404

            # Enabled with read+write + admin key
            stop = asyncio.Event()
            cfg = ServerConfig(
                mcp_enabled=True,
                mcp_allow_write=True,
                api_key="api-tok",
                admin_api_key="adm-tok",
            )
            serving_on = Serving(cfg, model_name="tiny")
            async with TestClient(TestServer(create_app(serving_on, stop_event=stop))) as client:
                # Untrusted Origin rejected with 403
                bad_origin = await client.post(
                    "/mcp",
                    json=_rpc("ping"),
                    headers={"Origin": "https://evil.example", "Authorization": "Bearer api-tok"},
                )
                assert bad_origin.status == 403

                # Missing API key rejected with 401
                unauth = await client.post("/mcp", json=_rpc("ping"))
                assert unauth.status == 401

                # Valid API key allows status (read)
                status_resp = await client.post(
                    "/mcp",
                    json=_rpc("tools/call", {"name": "status", "arguments": {}}),
                    headers={"Authorization": "Bearer api-tok"},
                )
                assert status_resp.status == 200
                status_body = await status_resp.json()
                assert status_body["result"]["structuredContent"]["models"] == ["tiny"]
                assert "api-tok" not in json.dumps(status_body)
                assert "adm-tok" not in json.dumps(status_body)

                # Regular API key CANNOT invoke stop
                denied_stop = await client.post(
                    "/mcp",
                    json=_rpc("tools/call", {"name": "stop", "arguments": {}}),
                    headers={"Authorization": "Bearer api-tok"},
                )
                assert denied_stop.status == 200
                denied_body = await denied_stop.json()
                assert denied_body["error"]["code"] == PERMISSION_DENIED
                assert not stop.is_set()

                # Valid admin key triggers graceful drain
                ok_stop = await client.post(
                    "/mcp",
                    json=_rpc("tools/call", {"name": "stop", "arguments": {}}),
                    headers={"x-api-key": "api-tok", "x-admin-api-key": "adm-tok"},
                )
                assert ok_stop.status == 200
                ok_body = await ok_stop.json()
                assert ok_body["result"]["structuredContent"]["stopping"] is True
                assert stop.is_set()

        asyncio.run(run())

    def test_remote_http_requires_admin_key_when_api_key_is_unset(self) -> None:
        policy = McpAccessPolicy(
            transport="http", allow_write=True, api_key=None, admin_api_key="adm-secret"
        )
        # Unauthenticated remote request MUST be rejected with 401
        with pytest.raises(McpPermissionError) as err:
            policy.authorize_http_request({}, remote_is_loopback=False)
        assert err.value.context["http_status"] == 401

        # Wrong key rejected with 401
        with pytest.raises(McpPermissionError) as wrong:
            policy.authorize_http_request(
                {"Authorization": "Bearer wrong"}, remote_is_loopback=False
            )
        assert wrong.value.context["http_status"] == 401

        # Valid admin key accepted
        policy.authorize_http_request(
            {"Authorization": "Bearer adm-secret"}, remote_is_loopback=False
        )
        policy.authorize_http_request({"x-admin-api-key": "adm-secret"}, remote_is_loopback=False)

    def test_wildcard_cors_and_duplicate_origins_and_bad_host_are_rejected(self) -> None:
        assert not is_allowed_origin("https://evil.example", ("*",))
        policy = McpAccessPolicy(transport="http", allowed_origins=("*",))
        with pytest.raises(McpPermissionError) as err:
            policy.authorize_http_request(
                {"Origin": "https://evil.example", "Host": "127.0.0.1:8000"},
                remote_is_loopback=True,
            )
        assert err.value.context["http_status"] == 403

        # Duplicate Origin headers (even if one or both look loopback) are rejected
        for dup_origin in (
            {"Origin": "http://127.0.0.1:3000", "origin": "https://evil.example"},
            {"Origin": "http://127.0.0.1:3000", "origin": "http://localhost:3000"},
        ):
            with pytest.raises(McpPermissionError) as dup_origin_err:
                policy.authorize_http_request(
                    {**dup_origin, "Host": "127.0.0.1:8000"},
                    remote_is_loopback=True,
                )
            assert dup_origin_err.value.context["http_status"] == 403
            assert dup_origin_err.value.context["reason"] == "untrusted_origin"

        # Missing, duplicate, or non-loopback Host headers on unauthenticated loopback rejected
        for bad_hosts in (
            {},
            {"Host": "evil.example:8000"},
            {"Host": "127.0.0.1:8000", "host": "evil.example:8000"},
            {"Host": "127.0.0.1:8000", "host": "localhost:8000"},
        ):
            with pytest.raises(McpPermissionError) as host_err:
                policy.authorize_http_request(bad_hosts, remote_is_loopback=True)
            assert host_err.value.context["http_status"] == 403
            assert host_err.value.context["reason"] == "untrusted_host"

    def test_connect_access_fails_closed_on_whitespace_and_unknown_modes(self) -> None:
        server = McpServer(
            build_default_tools(McpServerContext()),
            policy=McpAccessPolicy(transport="stdio", allow_write=False),
        )
        for bad_mode in (" write ", "\twrite\n", "delete", 123):
            reply = asyncio.run(
                server.handle_message(
                    _rpc(
                        "tools/call",
                        {"name": "connect", "arguments": {"tool": "claude-code", "mode": bad_mode}},
                    )
                )
            )
            assert reply is not None
            assert reply["error"]["code"] == PERMISSION_DENIED

    def test_outbound_probes_block_ssrf_file_scheme_and_api_key_exfiltration(self) -> None:
        seen_calls: list[tuple[str, str | None]] = []
        ctx = McpServerContext(
            server_url="http://127.0.0.1:8000",
            api_key="super-secret-key",
            status_fetcher=lambda url, key: (
                seen_calls.append((url, key)) or {"reachable": True, "url": url}
            ),
            connect_check_runner=lambda _rec, srv, _to: (
                seen_calls.append((srv.base_url, srv.api_key)) or {"ok": True, "url": srv.base_url}
            ),
        )
        server = McpServer(
            build_default_tools(ctx),
            policy=McpAccessPolicy(transport="stdio", allow_write=False),
        )
        # Non-loopback URLs and file:// URIs must be rejected before fetching
        for bad_url in (
            "file:///etc/passwd",
            "http://attacker.example:9000",
            "https://169.254.169.254",
        ):
            r1 = asyncio.run(
                server.handle_message(
                    _rpc("tools/call", {"name": "status", "arguments": {"url": bad_url}})
                )
            )
            assert r1 is not None
            assert r1["result"]["isError"] is True
            r2 = asyncio.run(
                server.handle_message(
                    _rpc(
                        "tools/call",
                        {
                            "name": "connect",
                            "arguments": {"tool": "claude-code", "mode": "check", "url": bad_url},
                        },
                    )
                )
            )
            assert r2 is not None
            assert r2["result"]["isError"] is True
        assert seen_calls == []

        # Different loopback port must NOT receive the configured server's API key
        r3 = asyncio.run(
            server.handle_message(
                _rpc(
                    "tools/call", {"name": "status", "arguments": {"url": "http://127.0.0.1:9999"}}
                )
            )
        )
        assert r3 is not None
        assert r3["result"]["isError"] is False
        assert seen_calls == [("http://127.0.0.1:9999", None)]

        # Uncapped timeout in connect(check) is rejected
        r4 = asyncio.run(
            server.handle_message(
                _rpc(
                    "tools/call",
                    {
                        "name": "connect",
                        "arguments": {"tool": "claude-code", "mode": "check", "timeout": 9999},
                    },
                )
            )
        )
        assert r4 is not None
        assert r4["result"]["isError"] is True

    def test_bench_rejects_absolute_out_dir(self, tmp_path: Path) -> None:
        from ayaka.entrypoints.mcp.tools import _default_bench

        with pytest.raises(ValueError, match="relative path"):
            _default_bench({"model": "tiny", "device": "cpu", "out_dir": str(tmp_path / "escape")})

    def test_stdio_drains_oversized_frame_without_executing_tail(self) -> None:
        from io import BytesIO

        from ayaka.entrypoints.mcp.stdio import run_stdio_server

        server = McpServer(
            build_default_tools(McpServerContext()),
            policy=McpAccessPolicy(transport="stdio", allow_write=False),
        )
        # First line exceeds 64 bytes and embeds a valid JSON-RPC ping in its tail!
        injected_tail = json.dumps(_rpc("ping", req_id=99)).encode("utf-8")
        oversized = b"{" + b"a" * 80 + injected_tail + b"\n"
        valid_next = (json.dumps(_rpc("ping", req_id=2)) + "\n").encode("utf-8")
        stdin = BytesIO(oversized + valid_next)
        stdout = BytesIO()
        asyncio.run(run_stdio_server(server, stdin=stdin, stdout=stdout, max_message_bytes=64))
        replies = [json.loads(line) for line in stdout.getvalue().decode("utf-8").splitlines()]
        assert len(replies) == 2
        assert replies[0]["error"]["code"] == -32600
        assert replies[1]["id"] == 2
        assert replies[1]["result"] == {}

    def test_http_bridge_bounds_session_table(self) -> None:
        pytest.importorskip("aiohttp")
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        from ayaka.entrypoints.mcp.http import McpHttpBridge

        server = McpServer(
            build_default_tools(McpServerContext()),
            policy=McpAccessPolicy(transport="http", allow_write=False),
        )
        bridge = McpHttpBridge(server, max_sessions=2)

        async def run() -> None:
            app = web.Application()
            bridge.mount(app)
            async with TestClient(TestServer(app)) as client:
                ids: list[str] = []
                for idx in range(4):
                    resp = await client.post("/mcp", json=_rpc("initialize", req_id=idx + 1))
                    assert resp.status == 200
                    ids.append(resp.headers["Mcp-Session-Id"])
                assert len(bridge._sessions) == 2
                # Oldest session was evicted -> 404
                stale = await client.post(
                    "/mcp", json=_rpc("ping", req_id=10), headers={"Mcp-Session-Id": ids[0]}
                )
                assert stale.status == 404
                # Most recent session still active -> 200
                fresh = await client.post(
                    "/mcp", json=_rpc("ping", req_id=11), headers={"Mcp-Session-Id": ids[-1]}
                )
                assert fresh.status == 200

        asyncio.run(run())

    def test_loopback_host_checked_when_admin_key_set_without_api_key(self) -> None:
        policy = McpAccessPolicy(
            transport="http", allow_write=True, api_key=None, admin_api_key="adm-secret"
        )
        with pytest.raises(McpPermissionError) as err:
            policy.authorize_http_request({"Host": "evil.example:8000"}, remote_is_loopback=True)
        assert err.value.context["http_status"] == 403
        assert err.value.context["reason"] == "untrusted_host"
        # Loopback Host headers remain accepted for unauthenticated READ access.
        policy.authorize_http_request({"Host": "127.0.0.1:8000"}, remote_is_loopback=True)
        policy.authorize_http_request({"Host": "[::1]:8000"}, remote_is_loopback=True)

    def test_malformed_origin_and_host_headers_fail_closed(self) -> None:
        assert not is_allowed_origin("http://[invalid", ())
        assert not is_allowed_origin("http://127.0.0.1:notaport", ())
        for sneaky_origin in (
            "http://@127.0.0.1:8000",
            "http://user@127.0.0.1:8000",
            "http://:pass@127.0.0.1:8000",
            "http://127.0.0.1:8000/evil",
            "http://127.0.0.1:8000?a=1",
            "http://127.0.0.1:8000?",
            "http://127.0.0.1:8000#frag",
            "http://127.0.0.1:8000#",
            "http://127.0.0.1\\@evil.example:8000",
            " http://127.0.0.1:8000",
            "http://localhost%evil.example:8000",
            "http://localhost%25evil.example:8000",
        ):
            assert not is_allowed_origin(sneaky_origin, ()), sneaky_origin

        for non_loopback in (
            "localhost%evil.example",
            "localhost%25evil.example",
            "[localhost]",
            "[localhost%evil]",
            "127.0.0.1%eth0",
            "[127.0.0.1]",
            "::1%",
            "::1%a/b",
        ):
            assert not is_loopback_address(non_loopback), non_loopback
        assert is_loopback_address("::1%lo0")
        assert is_loopback_address("[::1%lo0]")

        policy = McpAccessPolicy(transport="http", allow_write=False)
        for bad_origin in (
            "http://[invalid",
            "http://127.0.0.1:99999",
            "http://@127.0.0.1:8000",
            "http://127.0.0.1:8000/path",
            "http://127.0.0.1:8000?",
            "http://127.0.0.1:8000#",
            "http://localhost%25evil.example:8000",
        ):
            with pytest.raises(McpPermissionError) as err:
                policy.authorize_http_request(
                    {"Origin": bad_origin, "Host": "127.0.0.1:8000"}, remote_is_loopback=True
                )
            assert err.value.context["http_status"] == 403
        for bad_host in (
            "[invalid",
            "127.0.0.1:abc",
            "127.0.0.1/evil",
            "user@127.0.0.1:8000",
            "@127.0.0.1:8000",
            ":pass@127.0.0.1:8000",
            "127.0.0.1?",
            "127.0.0.1#",
            "127.0.0.1\\evil",
            "localhost%evil.example:8000",
        ):
            with pytest.raises(McpPermissionError) as err:
                policy.authorize_http_request({"Host": bad_host}, remote_is_loopback=True)
            assert err.value.context["http_status"] == 403

    def test_resolve_server_info_brackets_ipv6_loopback(self) -> None:
        from ayaka.entrypoints.mcp.tools import _resolve_server_info
        from ayaka.entrypoints.server.serving import Serving

        serving = Serving(ServerConfig(host="::1", port=8000), model_name="m")
        info = _resolve_server_info(McpServerContext(serving=serving), {}, outbound_probe=True)
        assert info.base_url == "http://[::1]:8000"

    @pytest.mark.parametrize("redirect_code", [301, 302, 303, 307, 308])
    def test_default_status_fetch_refuses_redirects(self, redirect_code: int) -> None:
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from ayaka.entrypoints.mcp.tools import _default_status_fetch

        hits = 0

        class _TargetHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                nonlocal hits
                hits += 1
                self.send_response(200)
                self.end_headers()

        with HTTPServer(("127.0.0.1", 0), _TargetHandler) as target_httpd:
            target_port = target_httpd.server_address[1]
            target_thread = threading.Thread(
                target=target_httpd.serve_forever, kwargs={"poll_interval": 0.01}
            )
            target_thread.start()

            class _RedirectingHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                    pass

                def do_GET(self) -> None:
                    self.send_response(redirect_code)
                    self.send_header("Location", f"http://127.0.0.1:{target_port}/secret")
                    self.end_headers()

            try:
                with HTTPServer(("127.0.0.1", 0), _RedirectingHandler) as httpd:
                    thread = threading.Thread(
                        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}
                    )
                    thread.start()
                    try:
                        port = httpd.server_address[1]
                        report = _default_status_fetch(f"http://127.0.0.1:{port}", None)
                    finally:
                        httpd.shutdown()
                        thread.join()
            finally:
                target_httpd.shutdown()
                target_thread.join()

        assert report["reachable"] is True
        assert report["http_status"] == redirect_code
        assert report["models"] == []
        assert hits == 0

    @pytest.mark.parametrize("redirect_code", [301, 302, 303, 307, 308])
    def test_connect_check_refuses_redirects(self, redirect_code: int) -> None:
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        hits = 0

        class _TargetHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                nonlocal hits
                hits += 1
                self.send_response(200)
                self.end_headers()

            def do_POST(self) -> None:
                nonlocal hits
                hits += 1
                self.send_response(200)
                self.end_headers()

        with HTTPServer(("127.0.0.1", 0), _TargetHandler) as target_httpd:
            target_port = target_httpd.server_address[1]
            target_thread = threading.Thread(
                target=target_httpd.serve_forever, kwargs={"poll_interval": 0.01}
            )
            target_thread.start()

            class _RedirectingHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                    pass

                def do_GET(self) -> None:
                    if self.path == "/health":
                        body = json.dumps({"status": "ready"}).encode()
                        self.send_response(200)
                        self.send_header("content-type", "application/json")
                        self.send_header("content-length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(redirect_code)
                    self.send_header("Location", f"http://127.0.0.1:{target_port}/v1/models")
                    self.end_headers()

                def do_POST(self) -> None:
                    content_length = int(self.headers.get("content-length", "0"))
                    if content_length:
                        self.rfile.read(content_length)
                    self.send_response(redirect_code)
                    self.send_header("Location", f"http://127.0.0.1:{target_port}/v1/chat")
                    self.end_headers()

            server = McpServer(
                build_default_tools(McpServerContext()),
                policy=McpAccessPolicy(transport="stdio", allow_write=False),
            )
            try:
                with HTTPServer(("127.0.0.1", 0), _RedirectingHandler) as httpd:
                    thread = threading.Thread(
                        target=httpd.serve_forever, kwargs={"poll_interval": 0.01}
                    )
                    thread.start()
                    try:
                        port = httpd.server_address[1]
                        reply = asyncio.run(
                            server.handle_message(
                                _rpc(
                                    "tools/call",
                                    {
                                        "name": "connect",
                                        "arguments": {
                                            "tool": "claude-code",
                                            "mode": "check",
                                            "url": f"http://127.0.0.1:{port}",
                                            "timeout": 1.0,
                                        },
                                    },
                                )
                            )
                        )
                    finally:
                        httpd.shutdown()
                        thread.join()
            finally:
                target_httpd.shutdown()
                target_thread.join()

        assert reply is not None
        assert reply["result"]["isError"] is True
        assert reply["result"]["structuredContent"]["ok"] is False
        assert hits == 0

    def test_connect_and_plan_schemas_follow_known_tools(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ayaka.entrypoints.cli.connect import tools as connect_tools

        expected = list(connect_tools.known_tools())
        tools_by_name = {t.name: t for t in build_default_tools(McpServerContext())}
        assert tools_by_name["connect"].input_schema["properties"]["tool"]["enum"] == expected
        assert tools_by_name["plan"].input_schema["properties"]["for_tool"]["enum"] == expected

        extra_tools = dict(connect_tools.TOOLS)
        extra_tools["extra-cli"] = extra_tools["claude-code"]
        monkeypatch.setattr(connect_tools, "TOOLS", extra_tools)
        updated = {t.name: t for t in build_default_tools(McpServerContext())}
        assert "extra-cli" in updated["connect"].input_schema["properties"]["tool"]["enum"]
        assert "extra-cli" in updated["plan"].input_schema["properties"]["for_tool"]["enum"]

    def test_wildcard_cors_does_not_open_mcp_preflight_or_post(self) -> None:
        pytest.importorskip("aiohttp")
        from aiohttp.test_utils import TestClient, TestServer
        from multidict import CIMultiDict

        from ayaka.entrypoints.server.http import create_app
        from ayaka.entrypoints.server.serving import Serving

        serving = Serving(
            ServerConfig(host="127.0.0.1", port=0, mcp_enabled=True, cors_origins=("*",)),
            model_name="m",
        )

        async def run() -> None:
            app = create_app(serving)
            async with TestClient(TestServer(app)) as client:
                evil_opt = await client.options("/mcp", headers={"Origin": "https://evil.example"})
                assert evil_opt.status != 204
                assert "Access-Control-Allow-Origin" not in evil_opt.headers

                evil_post = await client.post(
                    "/mcp",
                    json=_rpc("ping"),
                    headers={"Origin": "https://evil.example"},
                )
                assert evil_post.status == 403
                assert "Access-Control-Allow-Origin" not in evil_post.headers

                dup_headers = CIMultiDict(
                    [("Origin", "http://127.0.0.1:3000"), ("Origin", "https://evil.example")]
                )
                dup_opt = await client.options("/mcp", headers=dup_headers)
                assert dup_opt.status != 204
                assert "Access-Control-Allow-Origin" not in dup_opt.headers

                dup_post = await client.post("/mcp", json=_rpc("ping"), headers=dup_headers)
                assert dup_post.status == 403
                assert "Access-Control-Allow-Origin" not in dup_post.headers

                local_opt = await client.options(
                    "/mcp", headers={"Origin": "http://127.0.0.1:3000"}
                )
                assert local_opt.status == 204
                assert local_opt.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:3000"

        asyncio.run(run())
