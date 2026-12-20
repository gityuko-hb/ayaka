"""Built-in local MCP tools: ``plan``, ``bench``, ``doctor``, ``connect``, ``status``, ``stop``.

Every tool calls directly into Ayaka's existing programmatic entrypoints—never shell strings and
never arbitrary code execution. Secrets (API keys, admin keys) are redacted from all outputs.
"""

from __future__ import annotations

import asyncio
import json
import math
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import urlsplit

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.configs.server import DEFAULT_PORT
from ayaka.core.errors import AyakaError, CapacityError
from ayaka.entrypoints.mcp.policy import ToolAccessLevel, is_loopback_address
from ayaka.entrypoints.mcp.protocol import McpToolDefinition, McpToolOutcome
from ayaka.utils.dtypes import COMPUTE_DTYPES

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from http.client import HTTPMessage
    from typing import IO

    from ayaka.entrypoints.cli.connect.tools import ServerInfo, ToolRecord
    from ayaka.entrypoints.server.serving import Serving

__all__ = ["McpServerContext", "build_default_tools"]

_DTYPES: Final = {dtype.label: dtype for dtype in COMPUTE_DTYPES}


def _known_connect_tools() -> tuple[str, ...]:
    from ayaka.entrypoints.cli.connect.tools import known_tools

    return tuple(known_tools())


def _format_http_host(host: str) -> str:
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        return f"[{host}]"
    return host


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so outbound MCP probes cannot bounce off loopback."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"redirect refused ({msg})",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER: Final = urllib.request.build_opener(_NoRedirectHandler())

type PlanRunner = Callable[[Mapping[str, Any]], dict[str, Any]]
type DoctorRunner = Callable[[float], dict[str, Any]]
type BenchRunner = Callable[[Mapping[str, Any]], dict[str, Any]]
type StatusFetcher = Callable[[str, str | None], dict[str, Any]]
type ConnectCheckRunner = Callable[[ToolRecord, ServerInfo, float], dict[str, Any]]
type StopCallback = Callable[[], dict[str, Any]]


@dataclass(slots=True)
class McpServerContext:
    """Shared runtime handles and injectable hooks for Ayaka's local MCP tools.

    When mounted inside ``ayaka serve --mcp``, ``serving`` and ``stop_event`` point to the live
    server. In standalone ``ayaka mcp`` mode, ``server_url`` points to a running server to inspect.
    """

    serving: Serving | None = None
    stop_event: asyncio.Event | None = None
    server_url: str | None = None
    api_key: str | None = field(default=None, repr=False)
    admin_api_key: str | None = field(default=None, repr=False)
    plan_runner: PlanRunner | None = None
    doctor_runner: DoctorRunner | None = None
    bench_runner: BenchRunner | None = None
    status_fetcher: StatusFetcher | None = None
    connect_check_runner: ConnectCheckRunner | None = None
    stop_callback: StopCallback | None = None
    bench_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)


def _str_arg(args: Mapping[str, Any], key: str, *, required: bool = False) -> str | None:
    value = args.get(key)
    if value is None:
        if required:
            raise ValueError(f"{key!r} is required")
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key!r} must be a non-empty string")
    return value.strip()


def _int_arg(
    args: Mapping[str, Any], key: str, default: int | None, *, minimum: int = 0
) -> int | None:
    value = args.get(key, default)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{key!r} must be an integer >= {minimum}")
    return value


def _float_arg(
    args: Mapping[str, Any],
    key: str,
    default: float,
    *,
    minimum: float = 0.0,
    maximum: float | None = None,
) -> float:
    value = args.get(key, default)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= minimum
    ):
        raise ValueError(f"{key!r} must be a finite number > {minimum}")
    result = float(value)
    if maximum is not None and result > maximum:
        raise ValueError(f"{key!r} must be <= {maximum}")
    return result


def _origin_key(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"url must be an http:// or https:// URL, got {url!r}")
    port = parts.port if parts.port is not None else (443 if scheme == "https" else 80)
    return (scheme, parts.hostname.lower(), port)


def _validate_probe_url(url: str, *, trusted_url: str | None) -> tuple[str, bool]:
    """Validate an outbound probe URL and report whether it matches the trusted server origin."""
    origin = _origin_key(url)
    same_as_trusted = trusted_url is not None and origin == _origin_key(trusted_url)
    if not same_as_trusted and not is_loopback_address(origin[1]):
        raise ValueError(
            f"outbound MCP probe refused non-loopback URL {url!r} outside the configured server"
        )
    return url, same_as_trusted


def _bool_arg(args: Mapping[str, Any], key: str, default: bool) -> bool:
    value = args.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key!r} must be a boolean")
    return value


def _engine_config_from_args(args: Mapping[str, Any], *, offline: bool) -> EngineConfig:
    model = _str_arg(args, "model", required=True)
    assert model is not None  # noqa: S101
    device = _str_arg(args, "device") or "auto"
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    dtype_label = _str_arg(args, "dtype") or "fp16"
    if dtype_label not in _DTYPES:
        raise ValueError(f"dtype must be one of {', '.join(sorted(_DTYPES))}")
    kv_reserve = _int_arg(args, "kv_reserve_tokens", 4096, minimum=1)
    assert kv_reserve is not None  # noqa: S101
    max_model_len = _int_arg(args, "max_model_len", None, minimum=1)
    max_running = _int_arg(args, "max_running", None, minimum=1)
    return EngineConfig(
        source=ModelSourceConfig(model, offline=offline),
        device=DeviceConfig(device=device, dtype=_DTYPES[dtype_label]),
        cache=CacheConfig(kv_reserve_tokens=kv_reserve),
        scheduler=SchedulerConfig(max_running=max_running),
        max_model_len=max_model_len,
    )


def _default_plan(args: Mapping[str, Any]) -> dict[str, Any]:
    from ayaka.engine.build import plan_engine
    from ayaka.entrypoints.cli._plan import plan_report, shortfall_of, tool_fit
    from ayaka.entrypoints.cli.connect.tools import tool_record

    config = _engine_config_from_args(args, offline=True)
    model = config.source.model
    for_tool = _str_arg(args, "for_tool")
    try:
        plan = plan_engine(config)
    except CapacityError as exc:
        return {"fits": False, "model": model, "shortfall": asdict(shortfall_of(exc))}
    report = plan_report(plan, model)
    if for_tool is not None:
        record = tool_record(for_tool)
        if record is None:
            raise ValueError(
                f"unknown for_tool {for_tool!r}; known: {', '.join(_known_connect_tools())}"
            )
        fit = tool_fit(plan, record)
        report["for"] = asdict(fit) | {"needed_tokens": fit.needed_tokens, "fits": fit.fits}
    return report


def _default_doctor(min_disk_gib: float) -> dict[str, Any]:
    from ayaka.entrypoints.cli._doctor import run_doctor

    return run_doctor(min_disk_gib=min_disk_gib).as_json()


def _default_bench(args: Mapping[str, Any]) -> dict[str, Any]:
    from ayaka.entrypoints.bench._results import validate_results, write_results
    from ayaka.entrypoints.bench.command import BenchOptions, run_bench

    out_raw = _str_arg(args, "out_dir")
    out_path: Path | None = None
    if out_raw is not None:
        candidate = Path(out_raw)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("out_dir must be a relative path inside the working directory")
        base_dir = Path.cwd().resolve()
        resolved = (base_dir / candidate).resolve()
        if not resolved.is_relative_to(base_dir):
            raise ValueError("out_dir must stay inside the working directory")
        out_path = resolved
    config = _engine_config_from_args(args, offline=True)
    quick = _bool_arg(args, "quick", True)
    seed = _int_arg(args, "seed", 0, minimum=0)
    assert seed is not None  # noqa: S101
    options = BenchOptions(model=config.source.model, quick=quick, seed=seed)
    results = run_bench(config, options, say=lambda _line: None)
    problems = validate_results(results)
    if problems:
        return {"valid": False, "errors": problems, "results": results}
    if out_path is not None:
        written, _ = write_results(results, out_path, None)
        results = {**results, "written_path": str(written)}
    return results


def _default_status_fetch(url: str, api_key: str | None) -> dict[str, Any]:
    _origin_key(url)
    root = url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    health_req = urllib.request.Request(f"{root}/health")  # noqa: S310
    try:
        with _NO_REDIRECT_OPENER.open(health_req, timeout=2.0) as resp:
            health = json.loads(resp.read().decode("utf-8", errors="replace"))
            health_status = resp.status
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            health = json.loads(body)
        except ValueError:
            health = {"status": f"http_{exc.code}"}
        health_status = exc.code
    except OSError as exc:
        return {"reachable": False, "url": root, "error": str(exc)}

    models: list[object] = []
    models_req = urllib.request.Request(f"{root}/v1/models", headers=headers)  # noqa: S310
    try:
        with _NO_REDIRECT_OPENER.open(models_req, timeout=2.0) as resp:
            listing: object = json.loads(resp.read().decode("utf-8", errors="replace"))
            if isinstance(listing, dict):
                raw_data = cast("dict[str, Any]", listing).get("data")
                if isinstance(raw_data, list):
                    models = cast("list[object]", raw_data)
    except (OSError, ValueError):
        pass

    return {
        "reachable": True,
        "url": root,
        "http_status": health_status,
        "health": health,
        "models": models,
    }


def _resolve_server_info(
    context: McpServerContext, args: Mapping[str, Any], *, outbound_probe: bool = False
) -> ServerInfo:
    from ayaka.entrypoints.cli.connect.tools import ServerInfo

    explicit_url = _str_arg(args, "url")
    explicit_model = _str_arg(args, "model")
    small_model = _str_arg(args, "small_model")
    if context.serving is not None:
        cfg = context.serving.config
        host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::") else cfg.host  # noqa: S104
        trusted_url = f"http://{_format_http_host(host)}:{cfg.port}"
        url = explicit_url or trusted_url
        trusted_key = cfg.api_key or context.api_key
        if outbound_probe:
            url, same_origin = _validate_probe_url(url, trusted_url=trusted_url)
            api_key = trusted_key if same_origin else None
        else:
            if explicit_url is not None:
                _origin_key(explicit_url)
            api_key = trusted_key
        model = explicit_model or context.serving.model_name
        ctx_tokens = context.serving.max_context_tokens or context.serving.max_model_len or None
        return ServerInfo(
            base_url=url,
            api_key=api_key,
            model=model,
            small_model=small_model,
            context_tokens=ctx_tokens,
        )
    trusted_url = context.server_url or f"http://127.0.0.1:{DEFAULT_PORT}"
    url = explicit_url or trusted_url
    if outbound_probe:
        url, same_origin = _validate_probe_url(url, trusted_url=trusted_url)
        api_key = context.api_key if same_origin else None
    else:
        if explicit_url is not None:
            _origin_key(explicit_url)
        api_key = context.api_key
    return ServerInfo(
        base_url=url,
        api_key=api_key,
        model=explicit_model or "<model>",
        small_model=small_model,
    )


def _connect_access(args: Mapping[str, Any]) -> ToolAccessLevel:
    mode = args.get("mode", "show")
    if mode is None:
        return ToolAccessLevel.READ
    if isinstance(mode, str) and mode.strip() in ("show", "check"):
        return ToolAccessLevel.READ
    return ToolAccessLevel.WRITE_CONTROL


def build_default_tools(context: McpServerContext) -> tuple[McpToolDefinition, ...]:
    """Build the six local MCP tools bound to ``context``, sorted by name."""
    connect_tools = _known_connect_tools()

    async def handle_plan(args: Mapping[str, Any]) -> McpToolOutcome:
        runner = context.plan_runner or _default_plan
        try:
            report = await asyncio.to_thread(runner, args)
        except (ValueError, AyakaError) as exc:
            return McpToolOutcome({"error": str(exc)}, is_error=True)
        return McpToolOutcome(report, is_error=False)

    async def handle_doctor(args: Mapping[str, Any]) -> McpToolOutcome:
        try:
            min_disk = _float_arg(args, "min_disk_gib", 5.0, minimum=0.0)
            runner = context.doctor_runner or _default_doctor
            report = await asyncio.to_thread(runner, min_disk)
        except (ValueError, AyakaError) as exc:
            return McpToolOutcome({"error": str(exc)}, is_error=True)
        return McpToolOutcome(report, is_error=False)

    async def handle_bench(args: Mapping[str, Any]) -> McpToolOutcome:
        if context.bench_lock.locked():
            return McpToolOutcome(
                {"error": "a benchmark run is already in progress"}, is_error=True
            )
        async with context.bench_lock:
            runner = context.bench_runner or _default_bench
            try:
                results = await asyncio.to_thread(runner, args)
            except (ValueError, AyakaError, OSError, RuntimeError) as exc:
                return McpToolOutcome({"error": str(exc)}, is_error=True)
            return McpToolOutcome(results, is_error=results.get("valid") is False)

    async def handle_connect(args: Mapping[str, Any]) -> McpToolOutcome:
        from ayaka.entrypoints.cli.connect.check import run_check
        from ayaka.entrypoints.cli.connect.tools import (
            redact,
            render_config,
            tool_record,
            tool_version,
        )
        from ayaka.entrypoints.cli.connect.write import write_config

        try:
            tool_name = _str_arg(args, "tool", required=True)
            assert tool_name is not None  # noqa: S101
            mode = _str_arg(args, "mode") or "show"
            if mode not in ("show", "check", "write"):
                raise ValueError("mode must be 'show', 'check', or 'write'")
            record = tool_record(tool_name)
            if record is None:
                raise ValueError(
                    f"unknown tool {tool_name!r}; known: {', '.join(_known_connect_tools())}"
                )
            server = _resolve_server_info(context, args, outbound_probe=(mode == "check"))
            version = await asyncio.to_thread(tool_version, record)
            if mode == "show":
                rendered = redact(render_config(record, server, "", version), server)
                return McpToolOutcome(
                    {
                        "tool": record.name,
                        "mode": "show",
                        "config_path": str(record.config_path()),
                        "usage": record.usage,
                        "content": rendered,
                    }
                )
            if mode == "check":
                timeout = _float_arg(args, "timeout", 30.0, minimum=0.0, maximum=60.0)
                if context.connect_check_runner is not None:
                    report_dict = await asyncio.to_thread(
                        context.connect_check_runner, record, server, timeout
                    )
                else:
                    report = await asyncio.to_thread(
                        run_check, record, server, timeout=timeout, version=version
                    )
                    report_dict = report.as_json()
                return McpToolOutcome(report_dict, is_error=not bool(report_dict.get("ok", True)))
            # mode == "write": only writes to the tool's registered config path with backup
            create_dirs = _bool_arg(args, "create_dirs", False)
            path = record.config_path()

            def _read_existing() -> str:
                for alt in record.alternates:
                    if (path.parent / alt).exists() and not path.exists():
                        raise ValueError(
                            f"{path.parent / alt} holds this tool's settings; "
                            "merge manually instead"
                        )
                return path.read_text(encoding="utf-8") if path.exists() else ""

            current = await asyncio.to_thread(_read_existing)
            content = render_config(record, server, current, version)
            lines: list[str] = []
            result = await asyncio.to_thread(
                write_config,
                path,
                content,
                confirm=lambda _q: True,
                create_dirs=create_dirs,
                show=lines.append,
                redactor=lambda text: redact(text, server),
            )
            return McpToolOutcome(
                {
                    "tool": record.name,
                    "mode": "write",
                    "path": str(result.path),
                    "changed": result.changed,
                    "written": result.written,
                    "backup": str(result.backup) if result.backup is not None else None,
                    "diff": redact("\n".join(lines), server),
                    "usage": record.usage,
                }
            )
        except (ValueError, OSError, AyakaError) as exc:
            return McpToolOutcome({"error": str(exc)}, is_error=True)

    async def handle_status(args: Mapping[str, Any]) -> McpToolOutcome:
        if context.serving is not None:
            serving = context.serving
            return McpToolOutcome(
                {
                    "mode": "embedded",
                    "status": serving.status.value,
                    "stalled": serving.stalled(),
                    "progress_age_seconds": round(serving.progress_age(), 3),
                    "models": list(serving.model_names),
                    "max_model_len": serving.max_model_len or None,
                    "max_context_tokens": serving.max_context_tokens or None,
                    "prefix_cache": serving.prefix_cache,
                    "host": serving.config.host,
                    "port": serving.config.port,
                    "api_key_required": serving.config.api_key is not None,
                    "mcp_allow_write": serving.config.mcp_allow_write,
                }
            )
        try:
            trusted_url = context.server_url or f"http://127.0.0.1:{DEFAULT_PORT}"
            url = _str_arg(args, "url") or trusted_url
            url, same_origin = _validate_probe_url(url, trusted_url=trusted_url)
            fetcher = context.status_fetcher or _default_status_fetch
            report = await asyncio.to_thread(fetcher, url, context.api_key if same_origin else None)
        except ValueError as exc:
            return McpToolOutcome({"error": str(exc)}, is_error=True)
        return McpToolOutcome(report, is_error=not bool(report.get("reachable", True)))

    async def handle_stop(_args: Mapping[str, Any]) -> McpToolOutcome:
        if context.stop_callback is not None:
            return McpToolOutcome(context.stop_callback())
        if context.stop_event is not None:
            context.stop_event.set()
            return McpToolOutcome({"stopping": True, "mode": "graceful_drain"})
        return McpToolOutcome(
            {
                "stopping": False,
                "error": "no live Ayaka server is attached to this MCP process",
            },
            is_error=True,
        )

    return (
        McpToolDefinition(
            name="bench",
            description="Run an in-process Ayaka benchmark and sanity gate for a local model.",
            input_schema={
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Local model directory or cached id.",
                    },
                    "device": {"type": "string", "enum": ["auto", "cpu", "cuda"]},
                    "dtype": {"type": "string", "enum": sorted(_DTYPES)},
                    "quick": {"type": "boolean", "default": True},
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                    "max_running": {"type": "integer", "minimum": 1},
                    "out_dir": {"type": "string"},
                },
                "required": ["model"],
            },
            access_level=ToolAccessLevel.WRITE_CONTROL,
            handler=handle_bench,
        ),
        McpToolDefinition(
            name="connect",
            description=(
                "Show, verify (--check), or write (--write) a coding tool configuration "
                f"({', '.join(connect_tools)}). API keys are always redacted."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": list(connect_tools)},
                    "mode": {
                        "type": "string",
                        "enum": ["show", "check", "write"],
                        "default": "show",
                    },
                    "url": {"type": "string"},
                    "model": {"type": "string"},
                    "small_model": {"type": "string"},
                    "create_dirs": {"type": "boolean", "default": False},
                    "timeout": {"type": "number", "exclusiveMinimum": 0, "default": 30.0},
                },
                "required": ["tool"],
            },
            access_level=_connect_access,
            handler=handle_connect,
        ),
        McpToolDefinition(
            name="doctor",
            description="Run read-only environment, CUDA, memory, and disk diagnostics.",
            input_schema={
                "type": "object",
                "properties": {
                    "min_disk_gib": {"type": "number", "exclusiveMinimum": 0, "default": 5.0},
                },
            },
            access_level=ToolAccessLevel.READ,
            handler=handle_doctor,
        ),
        McpToolDefinition(
            name="plan",
            description="Compute memory and KV-cache fit for a model without loading weights.",
            input_schema={
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Local model directory or cached id.",
                    },
                    "device": {"type": "string", "enum": ["auto", "cpu", "cuda"]},
                    "dtype": {"type": "string", "enum": sorted(_DTYPES)},
                    "kv_reserve_tokens": {"type": "integer", "minimum": 1, "default": 4096},
                    "max_model_len": {"type": "integer", "minimum": 1},
                    "max_running": {"type": "integer", "minimum": 1},
                    "for_tool": {"type": "string", "enum": list(connect_tools)},
                },
                "required": ["model"],
            },
            access_level=ToolAccessLevel.READ,
            handler=handle_plan,
        ),
        McpToolDefinition(
            name="status",
            description="Report health, readiness, and served models of the local Ayaka server.",
            input_schema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Server root URL in standalone mode."},
                },
            },
            access_level=ToolAccessLevel.READ,
            handler=handle_status,
        ),
        McpToolDefinition(
            name="stop",
            description="Request a graceful drain and shutdown of the attached Ayaka server.",
            input_schema={"type": "object", "properties": {}},
            access_level=ToolAccessLevel.WRITE_CONTROL,
            handler=handle_stop,
        ),
    )
