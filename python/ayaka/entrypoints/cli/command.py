"""The ``ayaka`` command line.

::

    ayaka run MODEL -p "Once upon a time" --max-tokens 64
    ayaka serve MODEL --port 8000 --tool-call-parser hermes
    ayaka plan MODEL --device cuda --dtype fp16
    ayaka info
    ayaka doctor [--output json]
    ayaka config show
    ayaka connect claude-code [--write | --check | --observe]
    ayaka bench MODEL [--quick] [--out DIR] [--record DIR]
    ayaka replay SESSION --model MODEL [--host-kv] [--output text|json]

Importing this module imports neither torch nor aiohttp: ``--help`` and every argument error are
answered without them.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
from typing import TYPE_CHECKING, Any, Final, TextIO, cast

from ayaka.configs.cache import (
    CacheConfig,
    SealKVGuardPolicy,
    SealKVIndexLayout,
    SealKVReadMode,
    StateCheckpointPolicy,
)
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig, check_removed_flags
from ayaka.configs.host_memory import (
    ExpertPinMode,
    ExpertWarmupMode,
    HostCodecName,
    HostMemoryConfig,
    WeightPlacementMode,
    WeightResidencyMode,
)
from ayaka.configs.model import RopeScaling
from ayaka.configs.model_source import (
    DirectIoMode,
    ModelSourceConfig,
    PackCacheMode,
    PackVerifyMode,
)
from ayaka.configs.scheduler import SchedulerBackendName, SchedulerConfig, StepComposerName
from ayaka.configs.speculative import (
    SpeculativeConfig,
)
from ayaka.core.errors import (
    AyakaError,
    CapabilityError,
    CapacityError,
    ConfigError,
    EngineError,
    InvalidRequestError,
    ModelLoadError,
)
from ayaka.core.params import SamplingParams
from ayaka.core.types import FinishReason
from ayaka.engine.llm import LLM
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.entrypoints.cli._settings import (
    config_file_path,
    describe_server,
    flag_values,
    read_config_file,
    server_config,
)
from ayaka.entrypoints.console import (
    EXIT_BUG,
    EXIT_ENGINE,
    EXIT_INTERRUPTED,
    EXIT_LOAD,
    EXIT_MEMORY,
    EXIT_MISSING,
    EXIT_OK,
    EXIT_USAGE,
    say,
)
from ayaka.entrypoints.parsers.formats import message_format
from ayaka.entrypoints.parsers.messages import MessageParser
from ayaka.tokenizers.contracts import ChatMessage
from ayaka.utils.dtypes import COMPUTE_DTYPES
from ayaka.utils.logging import init_logger

if TYPE_CHECKING:
    import argparse
    from collections.abc import Iterator, Sequence

    from ayaka.core.outputs import RequestOutput

__all__ = ["main"]

_DTYPES: Final = {dtype.label: dtype for dtype in COMPUTE_DTYPES}
_EMBED_OFFLOAD: Final[dict[str, bool | None]] = {"auto": None, "on": True, "off": False}


def _parser() -> argparse.ArgumentParser:
    return build_parser()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        check_removed_flags(raw_argv)
    except ConfigError as exc:
        return _report(exc)
    parser = _parser()
    args = parser.parse_args(raw_argv)
    if args.command is None:
        parser.print_usage(sys.stderr)
        say("error: no command given; try 'ayaka run --help' or 'ayaka serve --help'")
        return EXIT_USAGE
    if args.command == "config" and args.action is None:
        say("error: say what to do: ayaka config show")
        return EXIT_USAGE
    if getattr(args, "verbose", 0):
        init_logger("ayaka", level=logging.DEBUG if args.verbose > 1 else logging.INFO)
    elif args.command == "serve":
        init_logger("ayaka", level=logging.INFO)
    try:
        handler = {
            "quantize": _quantize,
            "serve": _serve,
            "run": _run,
            "plan": _plan,
            "pack": _pack,
            "info": _info,
            "doctor": _doctor,
            "config": _config_show,
            "connect": _connect,
            "bench": _bench,
            "mcp": _mcp,
            "replay": _replay,
            "engine-server": _engine_server,
            "render-server": _render_server,
        }[args.command]
        return handler(args)
    except KeyboardInterrupt:
        say("interrupted")
        return EXIT_INTERRUPTED
    except AyakaError as exc:
        return _report(exc)
    except Exception as exc:
        if getattr(args, "verbose", 0):
            raise
        say(f"error: unexpected {type(exc).__name__}: {exc} (run with -v for the traceback)")
        return EXIT_BUG


def _pack(args: argparse.Namespace) -> int:
    from ayaka.model_loader.packer import PackQuantMode, pack_checkpoint

    report = pack_checkpoint(
        args.model,
        args.out,
        compute_dtype=_DTYPES[args.dtype],
        quant_mode=cast("PackQuantMode", args.quant),
        fsync=bool(args.fsync),
    )
    say(
        f"packed {report.tensor_count} tensors ({report.total_bytes / (1024 * 1024):.2f} MiB, "
        f"quant={report.quant_mode}) -> {report.output_path} in {report.elapsed_seconds:.2f}s"
    )
    return EXIT_OK


def _quantize(args: argparse.Namespace) -> int:
    from decimal import Decimal, InvalidOperation
    from pathlib import Path

    from ayaka.layers.quantization.checkpoint import (
        measure_cuda_load,
        quantize_checkpoint,
        read_checkpoint,
    )
    from ayaka.memory.budget import WeightBudget

    try:
        budget = None
        if args.fit_vram is not None:
            amount = Decimal(args.fit_vram)
            if not amount.is_finite() or amount <= 0 or amount > 2**33:
                raise ValueError("invalid VRAM budget in GiB")
            budget = WeightBudget(
                int(amount * (1 << 30)),
                args.kv_bytes,
                args.graph_bytes,
                args.workspace_bytes,
                args.other_bytes,
            )
        elif any((args.kv_bytes, args.graph_bytes, args.workspace_bytes, args.other_bytes)):
            raise ValueError("reserved bytes require --fit-vram")
        if not args.quant and budget is None:
            raise ValueError("provide --quant or --fit-vram")
        samples = read_checkpoint(Path(args.calibration)) if args.calibration else None
        report = quantize_checkpoint(
            read_checkpoint(Path(args.model)),
            Path(args.output),
            quant=args.quant,
            budget=budget,
            calibration=samples,
            fit_cuda_arena=args.measure_load and budget is not None,
        )
    except (InvalidOperation, ValueError, OSError, RuntimeError, AssertionError) as exc:
        say(f"quantize failed ({exc})")
        return EXIT_USAGE
    say(
        f"QuantPlan v{report.plan.version} file={report.file_bytes} "
        f"resident_payload={report.resident_bytes} "
        f"peak_load_payload={report.peak_load_bytes} unique_weights={report.unique_weights} "
        f"bpw={report.bpw:.6f}"
    )
    if args.measure_load:
        try:
            resident, peak = measure_cuda_load(Path(args.output))
        except (RuntimeError, AssertionError, ValueError) as exc:
            say(f"archive written, CUDA measurement failed ({exc})")
            return EXIT_USAGE
        say(f"cuda_allocated={resident} cuda_peak_load={peak}")
        if budget and peak > budget.available:
            say(f"archive written, CUDA peak exceeds budget by {peak - budget.available} bytes")
            return EXIT_USAGE
    if budget:
        say(
            f"weights budget={budget.available} reserved={budget.total - budget.available} "
            f"calibration={'activations' if samples else 'weight error proxy'}"
        )
    return EXIT_OK


def _bench(args: argparse.Namespace) -> int:
    from ayaka.entrypoints.bench.command import bench_command

    return bench_command(args, _engine_config(args, max_running=args.max_running))


def _replay(args: argparse.Namespace) -> int:
    """Replay a recorded session trace and verify token parity and cache hit rate."""
    from ayaka.entrypoints.cli._replay import replay_command

    return replay_command(args, _engine_config(args, max_running=args.max_running))


def _run(args: argparse.Namespace) -> int:
    prompt = _read_prompt(args.prompt)
    sampling = SamplingParams(
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        max_tokens=args.max_tokens,
        stop=tuple(args.stop),
    )
    config = _engine_config(args)
    if not args.quiet:
        graphs = ", decode in CUDA graphs" if config.device.uses_cuda_graph else ""
        spec = f", speculative={config.speculative.method}" if config.speculative.enabled else ""
        say(
            f"running {args.model} on {config.device.device} in {config.device.dtype.label} "
            f"(ops backends: {', '.join(config.device.backends)}{graphs}{spec})"
        )
    with LLM.from_config(config) as llm:
        if not args.chat:
            return _print(llm.stream(prompt, sampling), sys.stdout)
        service = llm.tokenizer
        messages = message_format(service.chat_template)
        if messages is not None:
            sampling = dataclasses.replace(sampling, skip_special_tokens=False)
        chunks = llm.stream_chat([ChatMessage(role="user", content=prompt)], sampling)
        if messages is None:
            return _print(chunks, sys.stdout)
        thoughts = None if args.quiet else sys.stderr
        parser = MessageParser(messages.markers(service.tokenizer))
        return _print(_answers(chunks, parser, thoughts), sys.stdout)


def _parse_rows_flag(raw: str) -> int | None:
    """``--mlp-host-rows``: a count, or ``None`` for ``auto``."""
    if raw.strip() == "auto":
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(
            "host_memory.mlp_host_rows",
            "INVALID_VALUE",
            f"--mlp-host-rows takes a number of rows or 'auto', got {raw!r}",
        ) from exc


def _parse_rope_scaling_flag(
    raw: str | None,
) -> tuple[RopeScaling | None, float | None, bool]:
    """Parse ``--rope-scaling`` into ``(rope_scaling, yarn_factor, auto_yarn)``."""
    if raw is None or not raw.strip():
        return None, None, False
    spec = raw.strip()
    lower = spec.lower()
    if lower in ("auto", "yarn:auto"):
        return None, None, True
    if lower.startswith("yarn:"):
        factor_text = spec.split(":", 1)[1].strip()
        try:
            factor = float(factor_text)
        except ValueError as exc:
            raise ConfigError(
                "engine.rope_scaling",
                "INVALID_ROPE_SCALING",
                f"invalid --rope-scaling {raw!r}; expected 'yarn:auto', 'yarn:<factor>', or JSON",
            ) from exc
        return None, factor, False
    if spec.startswith("{"):
        from ayaka.utils.parsing import parse_json_strict

        try:
            parsed = parse_json_strict(spec)
        except ValueError as exc:
            raise ConfigError(
                "engine.rope_scaling",
                "INVALID_ROPE_SCALING",
                f"--rope-scaling JSON is invalid: {exc}",
            ) from exc
        if not isinstance(parsed, dict):
            raise ConfigError(
                "engine.rope_scaling",
                "INVALID_ROPE_SCALING",
                "--rope-scaling JSON must be an object",
            )
        parsed_map = cast("dict[str, Any]", parsed)
        orig = parsed_map.get("original_max_position_embeddings")
        if orig is None and parsed_map.get("rope_type", parsed_map.get("type")) == "yarn":
            factor_raw = parsed_map.get("factor")
            if isinstance(factor_raw, (int, float)) and not isinstance(factor_raw, bool):
                return None, float(factor_raw), False
        scaling = RopeScaling.from_hf(
            parsed_map,
            max_position_embeddings=int(orig) if isinstance(orig, int) else 1,
        )
        return scaling, None, False
    raise ConfigError(
        "engine.rope_scaling",
        "INVALID_ROPE_SCALING",
        f"invalid --rope-scaling {raw!r}; expected 'yarn:auto', 'yarn:<factor>', or JSON",
    )


def _engine_config(args: argparse.Namespace, *, max_running: int | None = 1) -> EngineConfig:
    """The engine configuration the flags describe; ``run`` runs one request at a time."""
    cache = CacheConfig(
        kv_reserve_tokens=args.kv_reserve_tokens,
        prefix_cache=args.prefix_cache,
        kv_dtype=args.kv_dtype,
        kv_fp8_scale=args.kv_fp8_scale,
        state_checkpoint_stride=args.state_checkpoint_stride,
        state_checkpoint_max_bytes=args.state_checkpoint_max_mb * 1024 * 1024,
        state_checkpoint_policy=cast(
            "StateCheckpointPolicy", getattr(args, "state_checkpoint_policy", "adaptive")
        ),
        sealkv_tiered=bool(getattr(args, "sealkv_tiered", False)),
        sealkv_group_budget=int(getattr(args, "sealkv_group_budget", 64)),
        sealkv_read_mode=cast("SealKVReadMode", getattr(args, "sealkv_read_mode", "guard")),
        sealkv_guard_policy=cast(
            "SealKVGuardPolicy", getattr(args, "sealkv_guard_policy", "calibrated")
        ),
        sealkv_guard_eps=float(getattr(args, "sealkv_guard_eps", 0.05)),
        sealkv_index_layout=cast(
            "SealKVIndexLayout", getattr(args, "sealkv_index_layout", "guard_box4")
        ),
    )
    if args.memory_ratio is not None:
        cache = dataclasses.replace(cache, memory_ratio=args.memory_ratio)
    host_kv = bool(getattr(args, "host_kv", False))
    ram_keep = float(getattr(args, "ram_keep", 0.20))
    host_kv_max_mb = getattr(args, "host_kv_max_mb", None)
    host_kv_codec = cast("HostCodecName", getattr(args, "host_kv_codec", "raw"))
    disk_kv_dir = getattr(args, "disk_kv_dir", None)
    disk_kv_max_mb = int(getattr(args, "disk_kv_max_mb", 8192))
    paged_expert_slots = int(getattr(args, "paged_expert_slots", 0))
    mlp_vram_fraction = float(getattr(args, "mlp_vram_fraction", 1.0))
    scheduler_backend = cast("SchedulerBackendName", getattr(args, "scheduler_backend", "auto"))
    raw_graph_buckets = getattr(args, "graph_buckets", None)
    rope_scaling, yarn_factor, auto_yarn = _parse_rope_scaling_flag(
        getattr(args, "rope_scaling", None)
    )
    device_cfg = DeviceConfig(
        device=args.device,
        dtype=_DTYPES[args.dtype],
        backends=tuple(name.strip() for name in args.backends.split(",") if name.strip()),
        cuda_graph=args.cuda_graph,
        piecewise_graph=args.piecewise_graph,
        sphere_blocks=args.sphere_blocks,
        pruned_head=bool(getattr(args, "pruned_head", False)),
        rope_table=not getattr(args, "no_rope_table", False),
        share_prefix_reads=bool(getattr(args, "share_prefix_reads", False)),
        vision_load=args.vision_load,
        reprofile=bool(getattr(args, "reprofile", False)),
    )
    if raw_graph_buckets:
        device_cfg = dataclasses.replace(
            device_cfg,
            graph_buckets=tuple(
                int(part.strip()) for part in str(raw_graph_buckets).split(",") if part.strip()
            ),
        )
    speculative = SpeculativeConfig(
        enabled=args.speculative != "off",
        method="lookup" if args.speculative == "off" else args.speculative,
        max_draft_tokens=args.spec_max_draft_tokens,
        controller=args.spec_controller,
        fixed_k=args.spec_fixed_k,
        draft_model=args.spec_draft_model,
        draft_confidence_threshold=args.spec_confidence_threshold,
        draft_context_cap=args.spec_context_cap,
        mtp_depth=args.spec_mtp_depth,
        mtp_vocab_limit=args.spec_mtp_vocab_limit,
        lookup_override_match=args.spec_lookup_override,
    )
    raw_composer = getattr(args, "step_composer", None)
    if args.mixed_batches and raw_composer == "strict_split":
        raise ConfigError(
            "scheduler.step_composer",
            "MIXED_COMPOSER_CONFLICT",
            "--mixed-batches conflicts with --step-composer strict_split; "
            "drop one or use --step-composer mixed_budget",
        )
    step_composer: StepComposerName = (
        cast("StepComposerName", raw_composer) if raw_composer is not None else "strict_split"
    )
    return EngineConfig(
        source=ModelSourceConfig(
            args.model,
            revision=args.revision,
            tokenizer=args.tokenizer,
            offline=args.offline,
            pack_cache=cast("PackCacheMode", getattr(args, "pack_cache", "off")),
            pack_verify=cast("PackVerifyMode", getattr(args, "pack_verify", "auto")),
            direct_io=cast("DirectIoMode", getattr(args, "direct_io", "auto")),
        ),
        device=device_cfg,
        cache=cache,
        scheduler=SchedulerConfig(
            max_running=max_running,
            max_tokens_per_step=args.max_tokens_per_step,
            policy=args.scheduling_policy,
            preemption_policy=args.preemption_policy,
            mixed_batches=args.mixed_batches,
            async_scheduling=args.async_scheduling,
            max_in_flight=int(getattr(args, "max_in_flight", 1)),
            slo_admission=args.slo_admission,
            default_ttft_slo_ms=args.ttft_slo_ms,
            step_composer=step_composer,
            tpot_slo_ms=getattr(args, "tpot_slo_ms", None),
            backend=scheduler_backend,
        ),
        host_memory=HostMemoryConfig(
            enabled=host_kv,
            ram_keep_fraction=ram_keep,
            max_host_kv_mb=host_kv_max_mb,
            allow_pageable=(args.device == "cpu"),
            host_codec=host_kv_codec,
            disk_kv_dir=disk_kv_dir,
            disk_kv_max_mb=disk_kv_max_mb,
            disk_kv_tenant_max_mb=getattr(args, "disk_kv_tenant_max_mb", None),
            disk_kv_ttl_seconds=getattr(args, "disk_kv_ttl_seconds", None),
            disk_kv_fsync=getattr(args, "disk_kv_fsync", False),
            paged_expert_slots=paged_expert_slots,
            expert_pin_mode=cast("ExpertPinMode", getattr(args, "expert_pin_mode", "auto")),
            expert_warmup=cast("ExpertWarmupMode", getattr(args, "expert_warmup", "async")),
            weight_residency=cast("WeightResidencyMode", getattr(args, "weight_residency", "auto")),
            paged_expert_lookahead=int(getattr(args, "paged_expert_lookahead", 0)),
            paged_expert_host_threads=int(getattr(args, "paged_expert_host_threads", 0)),
            mlp_vram_fraction=mlp_vram_fraction,
            offload_embed_to_host=_EMBED_OFFLOAD[getattr(args, "embed_offload", "auto")],
            weight_placement=cast("WeightPlacementMode", getattr(args, "weight_placement", "off")),
            weight_file_tier=bool(getattr(args, "weight_file_tier", False)),
            weight_ram_keep_mb=int(getattr(args, "weight_ram_keep_mb", 4096)),
            expert_ranking=getattr(args, "expert_ranking", None),
            mlp_host_rows=_parse_rows_flag(str(getattr(args, "mlp_host_rows", "0"))),
        ),
        structured_backend=args.structured_backend,
        speculative=speculative,
        max_model_len=args.max_model_len,
        rope_scaling=rope_scaling,
        yarn_factor=yarn_factor,
        auto_yarn=auto_yarn,
    )


def _serve(args: argparse.Namespace) -> int:
    import asyncio

    from ayaka.utils.import_utils import require_module

    config = server_config(args)
    engine = _engine_config(args, max_running=args.max_running)
    if config.engine_grpc is not None and args.record is not None:
        raise ConfigError(
            "server.engine_grpc",
            "INVALID_COMBINATION",
            "--record is not supported with --engine-grpc: session recording runs inside the "
            "local engine process",
            context={"flags": ("--engine-grpc", "--record")},
        )
    require_module("aiohttp", capability="ayaka serve", remedy="uv sync --extra serve")
    from ayaka.entrypoints.cli.serve import serve

    for line in describe_server(config, engine, args.model):
        say(line)
    asyncio.run(serve(config, engine, model_name=args.model, say=say, record=args.record))
    return EXIT_OK


def _plan(args: argparse.Namespace) -> int:
    import json
    from dataclasses import asdict, replace

    from ayaka.engine.build import plan_engine
    from ayaka.entrypoints.cli._plan import (
        plan_lines,
        plan_report,
        shortfall_lines,
        shortfall_of,
        tool_fit,
        tool_fit_lines,
    )
    from ayaka.entrypoints.cli.connect.tools import tool_record

    config = _engine_config(args, max_running=args.max_running)
    config = replace(config, source=replace(config.source, offline=True))
    try:
        plan = plan_engine(config)
    except CapacityError as exc:
        shortfall = shortfall_of(exc)
        if args.output == "json":
            report = {"fits": False, "model": args.model, "shortfall": asdict(shortfall)}
            print(json.dumps(report, indent=2))
        else:
            for line in shortfall_lines(shortfall):
                print(line)
        return EXIT_MEMORY
    record = tool_record(args.for_tool) if args.for_tool else None
    fit = tool_fit(plan, record) if record is not None else None
    if args.output == "json":
        report = plan_report(plan, args.model)
        if fit is not None:
            report["for"] = asdict(fit) | {"needed_tokens": fit.needed_tokens, "fits": fit.fits}
        print(json.dumps(report, indent=2))
    else:
        for line in plan_lines(plan, args.model) + (tool_fit_lines(fit) if fit else []):
            print(line)
    return EXIT_MEMORY if fit is not None and fit.fits is False else EXIT_OK


def _doctor(args: argparse.Namespace) -> int:
    """Run environment and memory diagnostics."""
    from ayaka.entrypoints.cli._doctor import doctor_command

    return doctor_command(args)


def _info(args: argparse.Namespace) -> int:
    import json

    from ayaka.entrypoints.cli._info import info_lines, info_report

    report = info_report()
    if args.output == "json":
        print(json.dumps(report.as_json(), indent=2))
    else:
        for line in info_lines(report):
            print(line)
    return EXIT_OK


def _config_show(args: argparse.Namespace) -> int:
    from ayaka.entrypoints.cli._info import config_rows

    server_config(args)
    file = config_file_path(args)
    rows = config_rows(flag_values(args), read_config_file(file) if file else {}, file)
    width = max(len(name) for name, _, _ in rows)
    print(f"configuration file: {file if file is not None else 'none'}")
    for name, value, source in rows:
        print(f"{name:<{width}}  {value}  [{source}]")
    return EXIT_OK


def _connect(args: argparse.Namespace) -> int:
    from ayaka.entrypoints.cli.connect.command import connect_command

    return connect_command(args)


def _mcp(args: argparse.Namespace) -> int:
    import asyncio

    from ayaka.entrypoints.cli._settings import read_key
    from ayaka.entrypoints.mcp.policy import McpAccessPolicy, is_loopback_address
    from ayaka.entrypoints.mcp.server import McpServer
    from ayaka.entrypoints.mcp.tools import McpServerContext, build_default_tools

    api_key = read_key(args.api_key_file) if args.api_key_file is not None else None
    admin_key = read_key(args.admin_api_key_file) if args.admin_api_key_file is not None else None
    if args.transport == "http":
        if args.allow_write and admin_key is None:
            raise ConfigError(
                "mcp.admin_api_key",
                "REQUIRED",
                "ayaka mcp --transport http --allow-write requires --admin-api-key-file",
            )
        if not is_loopback_address(args.host) and api_key is None and admin_key is None:
            raise ConfigError(
                "mcp.api_key",
                "REQUIRED",
                "non-loopback HTTP MCP requires --api-key-file or --admin-api-key-file",
            )
        from ayaka.utils.import_utils import require_module

        require_module(
            "aiohttp", capability="ayaka mcp --transport http", remedy="uv sync --extra serve"
        )
        from ayaka.entrypoints.mcp.http import serve_mcp_http

        policy = McpAccessPolicy(
            transport="http",
            allow_write=bool(args.allow_write),
            api_key=api_key,
            admin_api_key=admin_key,
        )
        context = McpServerContext(
            server_url=args.server_url,
            api_key=api_key,
            admin_api_key=admin_key,
        )
        server = McpServer(build_default_tools(context), policy=policy)
        asyncio.run(
            serve_mcp_http(
                server,
                host=args.host,
                port=args.port,
                on_ready=lambda h, p: say(f"MCP HTTP server listening on http://{h}:{p}/mcp"),
            )
        )
        return EXIT_OK

    from ayaka.entrypoints.mcp.stdio import run_stdio_server

    policy = McpAccessPolicy(
        transport="stdio",
        allow_write=bool(args.allow_write),
        api_key=api_key,
        admin_api_key=admin_key,
    )
    context = McpServerContext(
        server_url=args.server_url,
        api_key=api_key,
        admin_api_key=admin_key,
    )
    server = McpServer(build_default_tools(context), policy=policy)
    asyncio.run(run_stdio_server(server))
    return EXIT_OK


def _engine_server(args: argparse.Namespace) -> int:
    import asyncio

    from ayaka.entrypoints.grpc.runners import serve_engine_grpc
    from ayaka.utils.import_utils import require_module

    require_module("grpc", capability="ayaka engine-server", remedy="uv sync --extra grpc")
    engine = _engine_config(args, max_running=args.max_running)
    asyncio.run(serve_engine_grpc(engine, listen=args.listen, say=say))
    return EXIT_OK


def _render_server(args: argparse.Namespace) -> int:
    import asyncio

    from ayaka.configs.tokenizer import tokenizer_config_from_source
    from ayaka.entrypoints.grpc.runners import serve_render_grpc
    from ayaka.utils.import_utils import require_module

    require_module("grpc", capability="ayaka render-server", remedy="uv sync --extra grpc")
    cfg = server_config(args)
    source = ModelSourceConfig(
        args.model, revision=args.revision, tokenizer=args.tokenizer, offline=args.offline
    )
    tok_cfg = tokenizer_config_from_source(source)
    asyncio.run(
        serve_render_grpc(
            source,
            tok_cfg,
            cfg,
            model_name=args.model,
            listen=args.listen,
            max_model_len=args.max_model_len,
            say=say,
        )
    )
    return EXIT_OK


def _read_prompt(prompt: str | None) -> str:
    if prompt is not None:
        return prompt
    if sys.stdin is None or sys.stdin.isatty():
        raise InvalidRequestError("no prompt: pass one with -p, or pipe it to standard input")
    text = sys.stdin.read()
    if not text.strip():
        raise InvalidRequestError("the prompt on standard input is empty")
    return text.rstrip("\n")


def _answers(
    chunks: Iterator[RequestOutput], parser: MessageParser, thoughts: TextIO | None
) -> Iterator[RequestOutput]:
    """``chunks`` with only the answer as their text; the reasoning goes to ``thoughts``."""
    thinking = False
    for chunk in chunks:
        output = chunk.outputs[0]
        parser.note_tokens(output.token_ids)
        pieces = parser.feed(output.text)
        if chunk.finished:
            pieces += parser.finish()
        if thoughts is not None:
            for text in (text for reasoning, text in pieces if reasoning):
                thoughts.write(text)
                thinking = True
            if thinking and (chunk.finished or any(not reasoning for reasoning, _ in pieces)):
                thoughts.write("\n")
                thinking = False
            thoughts.flush()
        answer = "".join(text for reasoning, text in pieces if not reasoning)
        rest = chunk.outputs[1:]
        yield dataclasses.replace(chunk, outputs=(dataclasses.replace(output, text=answer), *rest))


def _print(chunks: Iterator[RequestOutput], out: TextIO) -> int:
    last: RequestOutput | None = None
    wrote = ""
    for chunk in chunks:
        last = chunk
        text = chunk.outputs[0].text
        if text:
            out.write(text)
            out.flush()
            wrote = text
    if wrote and not wrote.endswith("\n"):
        out.write("\n")
        out.flush()
    if last is None:
        raise EngineError("the engine produced no output")
    reason = last.outputs[0].finish_reason
    if reason in (FinishReason.ERROR, FinishReason.TIMEOUT):
        detail = last.error.message if last.error is not None else str(reason)
        say(f"error: generation failed: {detail}")
        return EXIT_ENGINE
    if last.error is not None:
        say(f"warning: {last.error.message}")
    return EXIT_OK


def _report(error: AyakaError) -> int:
    if isinstance(error, CapabilityError):
        say(f"error: {error.capability} is not available: {error.detail}")
        say(f"fix: {error.remedy}")
        return EXIT_MISSING
    say(f"error: {error.message if not isinstance(error, ConfigError) else error}")
    if isinstance(error, ModelLoadError):
        return EXIT_LOAD
    if isinstance(error, CapacityError):
        return EXIT_MEMORY
    if isinstance(error, (InvalidRequestError, ConfigError)):
        return EXIT_USAGE
    return EXIT_ENGINE
