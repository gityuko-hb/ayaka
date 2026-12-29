"""Remote :class:`~ayaka.engine.seam.EngineClient` backed by :class:`InferenceGrpcServer`."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any, cast

from ayaka.core.errors import (
    CapabilityError,
    EngineDeadError,
    EngineError,
    ErrorInfo,
    UnsupportedFeatureError,
)
from ayaka.core.outputs import CompletionOutput, RequestOutput
from ayaka.core.types import FinishReason
from ayaka.engine.async_llm import DEFAULT_MAX_PENDING, RequestStream
from ayaka.engine.seam import EngineHealth, EngineInfo, EngineState
from ayaka.entrypoints.grpc.errors import error_from_rpc
from ayaka.entrypoints.grpc.inference import INFERENCE_SERVICE_NAME
from ayaka.entrypoints.grpc.messages import (
    MAX_GRPC_MESSAGE_BYTES,
    decode_engine_health,
    decode_engine_info,
    decode_request_output,
    deserialize_proto,
    encode_generate_request,
    grpc_options,
    serialize_proto,
)
from ayaka.utils.import_utils import require_module

if TYPE_CHECKING:
    from ayaka.core.request import GenerateRequest
    from ayaka.core.types import RequestId

__all__ = ["GrpcEngineClient"]

_LOG = logging.getLogger("ayaka.grpc.client")


def _terminal_error_output(request_id: RequestId, error: ErrorInfo) -> RequestOutput:
    return RequestOutput(
        request_id=request_id,
        outputs=(CompletionOutput(index=0, finish_reason=FinishReason.ERROR),),
        finished=True,
        error=error,
    )


def _cancelled_output(request_id: RequestId) -> RequestOutput:
    return RequestOutput(
        request_id=request_id,
        outputs=(CompletionOutput(index=0, finish_reason=FinishReason.CANCELLED),),
        finished=True,
    )


def _grpc() -> Any:
    try:
        return require_module(
            "grpc",
            capability="grpc",
            remedy="install the grpc extra: uv sync --extra grpc",
        )
    except CapabilityError as exc:
        raise UnsupportedFeatureError(
            "remote engine client needs the grpc extra (grpcio), which is not installed",
            context={"features": ("grpc",)},
        ) from exc


class GrpcEngineClient:
    """Implements :class:`~ayaka.engine.seam.EngineClient` over gRPC with local health tracking."""

    def __init__(
        self,
        target: str,
        *,
        max_message_bytes: int = MAX_GRPC_MESSAGE_BYTES,
        watch_interval_seconds: float = 0.2,
        max_pending: int = DEFAULT_MAX_PENDING,
    ) -> None:
        self._target = target
        self._max_bytes = max_message_bytes
        self._watch_interval = watch_interval_seconds
        self._max_pending = max_pending
        self._channel: Any = None
        self._generate_rpc: Any = None
        self._abort_rpc: Any = None
        self._abort_all_rpc: Any = None
        self._health_rpc: Any = None
        self._info_rpc: Any = None
        self._watch_rpc: Any = None
        self._info: EngineInfo | None = None
        self._health = EngineHealth(state=EngineState.STOPPED, progress_at=0.0, busy=False)
        self._last_remote_progress_at: float | None = None
        self._streams: dict[RequestId, tuple[RequestStream, asyncio.Task[None], Any]] = {}
        self._watch_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._closed = False

    async def connect(self) -> GrpcEngineClient:
        """Open the async gRPC channel and synchronize initial info and health."""
        grpc = _grpc()
        _ = require_module("grpc.aio", capability="grpc", remedy="uv sync --extra grpc")
        channel = grpc.aio.insecure_channel(self._target, options=grpc_options(self._max_bytes))
        svc = INFERENCE_SERVICE_NAME
        self._channel = channel
        self._generate_rpc = channel.unary_stream(
            f"/{svc}/Generate",
            request_serializer=serialize_proto,
            response_deserializer=deserialize_proto,
        )
        self._abort_rpc = channel.unary_unary(
            f"/{svc}/Abort",
            request_serializer=serialize_proto,
            response_deserializer=deserialize_proto,
        )
        self._abort_all_rpc = channel.unary_unary(
            f"/{svc}/AbortAll",
            request_serializer=serialize_proto,
            response_deserializer=deserialize_proto,
        )
        self._health_rpc = channel.unary_unary(
            f"/{svc}/Health",
            request_serializer=serialize_proto,
            response_deserializer=deserialize_proto,
        )
        self._info_rpc = channel.unary_unary(
            f"/{svc}/GetEngineInfo",
            request_serializer=serialize_proto,
            response_deserializer=deserialize_proto,
        )
        self._watch_rpc = channel.unary_stream(
            f"/{svc}/WatchEngineState",
            request_serializer=serialize_proto,
            response_deserializer=deserialize_proto,
        )
        try:
            self._info = decode_engine_info(await self._info_rpc({}))
            self._apply_remote_health(await self._health_rpc({}))
        except grpc.aio.AioRpcError as exc:
            await channel.close()
            raise error_from_rpc(exc) from None
        self._closed = False
        self._watch_task = asyncio.create_task(self._watch_loop())
        return self

    @property
    def info(self) -> EngineInfo:
        """Fixed engine facts fetched when connecting."""
        if self._info is None:
            raise EngineError("GrpcEngineClient is not connected")
        return self._info

    def health(self) -> EngineHealth:
        """Most recent engine health snapshot."""
        return self._health

    async def fetch_health(self) -> EngineHealth:
        """Query engine health immediately over RPC and update the cached snapshot."""
        if self._health_rpc is None:
            raise EngineError("GrpcEngineClient is not connected")
        return self._apply_remote_health(await self._health_rpc({}))

    def _apply_remote_health(
        self,
        raw_payload: dict[str, object],
        *,
        snapshot_observed_at: float | None = None,
    ) -> EngineHealth:
        """Rebase a remote monotonic health snapshot onto this process's monotonic clock."""
        local_now = time.monotonic()
        raw = decode_engine_health(raw_payload)
        age_raw = raw_payload.get("progress_age_seconds")
        obs_raw = raw_payload.get("observed_at")
        if isinstance(age_raw, (int, float)) and not isinstance(age_raw, bool):
            age = max(0.0, float(age_raw))
            local_progress_at = local_now - age
        elif isinstance(obs_raw, (int, float)) and not isinstance(obs_raw, bool):
            age = max(0.0, float(obs_raw) - raw.progress_at)
            local_progress_at = local_now - age
        elif snapshot_observed_at is not None:
            age = max(0.0, snapshot_observed_at - raw.progress_at)
            local_progress_at = local_now - age
        elif (
            raw.busy
            and raw.state is EngineState.RUNNING
            and self._last_remote_progress_at == raw.progress_at
            and self._health.busy
            and self._health.state is EngineState.RUNNING
        ):
            local_progress_at = self._health.progress_at
        else:
            local_progress_at = local_now
        self._last_remote_progress_at = raw.progress_at
        self._health = EngineHealth(
            state=raw.state,
            progress_at=local_progress_at,
            busy=raw.busy,
        )
        return self._health

    async def add(self, request: GenerateRequest) -> RequestStream:
        """Submit ``request`` remotely and return a :class:`RequestStream` of its outputs."""
        if self._closed or self._generate_rpc is None:
            raise EngineError("remote engine client is shut down")
        if self._health.state is EngineState.DEAD:
            raise EngineDeadError("remote engine is dead")
        if self._health.state is not EngineState.RUNNING:
            raise EngineError(f"remote engine is {self._health.state.value}")
        grpc = _grpc()
        call = self._generate_rpc(encode_generate_request(request))
        try:
            md = dict(await call.initial_metadata())
            if self._closed:
                call.cancel()
                raise EngineError("remote engine client is shut down")
            if md.get("x-ayaka-admitted") != "1":
                await call.read()
                call.cancel()
                if self._closed:
                    raise EngineError("remote engine client is shut down")
                raise EngineError("remote engine ended Generate call before admission")
        except grpc.aio.AioRpcError as exc:
            call.cancel()
            if self._closed:
                raise EngineError("remote engine client is shut down") from None
            raise error_from_rpc(exc) from None

        stream = RequestStream(request.request_id, max_pending=self._max_pending)
        known_prompt = request.prompt if isinstance(request.prompt, tuple) else None
        task = asyncio.create_task(self._pump(request.request_id, stream, call, known_prompt))
        self._streams[request.request_id] = (stream, task, call)
        return stream

    def abort(self, request_id: RequestId) -> None:
        """Close local stream immediately and cancel the request on the remote engine."""
        entry = self._streams.pop(request_id, None)
        if entry is not None:
            stream, task, call = entry
            stream.close()
            call.cancel()
            task.cancel()
        if self._abort_rpc is not None and not self._closed:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            t = loop.create_task(self._send_abort(request_id))
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)

    def abort_all(self) -> None:
        """Ask the remote engine to cancel every active request at the next step boundary."""
        if self._abort_all_rpc is not None and not self._closed:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            t = loop.create_task(self._send_abort_all())
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)

    async def shutdown(self, grace: float = 0.0) -> None:
        """Close active client streams, stop watching health, and close the channel."""
        self._closed = True
        if grace > 0 and self._streams:
            pending = [task for _, task, _ in self._streams.values()]
            if pending:
                await asyncio.wait(pending, timeout=grace)
        tasks_to_wait: list[asyncio.Task[None]] = []
        for request_id in list(self._streams):
            stream, task, call = self._streams.pop(request_id)
            if not stream.finished and not stream.closed:
                stream.put(_cancelled_output(request_id))
            call.cancel()
            task.cancel()
            tasks_to_wait.append(task)
        if tasks_to_wait:
            await asyncio.gather(*tasks_to_wait, return_exceptions=True)
        if self._watch_task is not None:
            self._watch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._watch_task
            self._watch_task = None
        bg_tasks = list(self._bg_tasks)
        for bg in bg_tasks:
            bg.cancel()
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        self._generate_rpc = None
        self._abort_rpc = None
        self._abort_all_rpc = None
        self._health_rpc = None
        self._info_rpc = None
        self._watch_rpc = None
        if self._channel is not None:
            await self._channel.close()
            self._channel = None
        self._health = EngineHealth(
            state=EngineState.STOPPED, progress_at=time.monotonic(), busy=False
        )

    async def _pump(
        self,
        request_id: RequestId,
        stream: RequestStream,
        call: Any,
        known_prompt: tuple[int, ...] | None = None,
    ) -> None:
        grpc = _grpc()
        pending_prompt = known_prompt
        try:
            async for payload in call:
                output = decode_request_output(payload, default_prompt_token_ids=pending_prompt)
                pending_prompt = None
                stream.put(output)
        except grpc.aio.AioRpcError as exc:
            mapped = error_from_rpc(exc)
            if isinstance(mapped, EngineDeadError):
                self._health = EngineHealth(
                    state=EngineState.DEAD, progress_at=time.monotonic(), busy=False
                )
            if not stream.finished and not stream.closed:
                stream.put(_terminal_error_output(request_id, mapped.to_info()))
        except asyncio.CancelledError:
            if not stream.finished and not stream.closed:
                stream.close()
            raise
        except Exception as exc:
            _LOG.warning("failed to decode remote engine output for %s: %s", request_id, exc)
            with contextlib.suppress(Exception):
                call.cancel()
            if not stream.finished and not stream.closed:
                stream.put(
                    _terminal_error_output(
                        request_id,
                        ErrorInfo("engine_error", f"failed to decode remote engine output: {exc}"),
                    )
                )
        else:
            if not stream.finished and not stream.closed:
                stream.put(
                    _terminal_error_output(
                        request_id,
                        ErrorInfo("engine_error", "remote engine stream ended before final output"),
                    )
                )
        finally:
            current = self._streams.get(request_id)
            if current is not None and current[0] is stream:
                self._streams.pop(request_id, None)

    async def _send_abort(self, request_id: RequestId) -> None:
        with contextlib.suppress(Exception):
            await self._abort_rpc({"request_id": str(request_id)})

    async def _send_abort_all(self) -> None:
        with contextlib.suppress(Exception):
            await self._abort_all_rpc({})

    async def _watch_loop(self) -> None:
        if self._watch_rpc is None:
            return
        call = self._watch_rpc({"poll_interval_seconds": self._watch_interval})
        try:
            async for snap in call:
                obs_raw = snap.get("observed_at")
                snap_obs = (
                    float(obs_raw)
                    if isinstance(obs_raw, (int, float)) and not isinstance(obs_raw, bool)
                    else None
                )
                h_raw = snap.get("health")
                if isinstance(h_raw, dict):
                    self._apply_remote_health(
                        cast("dict[str, object]", h_raw),
                        snapshot_observed_at=snap_obs,
                    )
                i_raw = snap.get("info")
                if isinstance(i_raw, dict):
                    self._info = decode_engine_info(cast("dict[str, object]", i_raw))
        except asyncio.CancelledError:
            raise
        except Exception:
            if not self._closed:
                self._last_remote_progress_at = None
                self._health = EngineHealth(
                    state=EngineState.DEAD, progress_at=time.monotonic(), busy=False
                )
        finally:
            with contextlib.suppress(Exception):
                call.cancel()
