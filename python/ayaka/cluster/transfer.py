"""Storage-spec-aware KV/state transfer planner for Prefill -> Decode disaggregation.

Selects the exact transfer policy per cache group according to ``StorageSpec``:
- ``KVGroup`` (full), ``LatentKVGroup``, ``SparseIndexGroup`` -> ``TransferPolicy.FULL_SUFFIX``
- ``RecurrentStateGroup`` -> ``TransferPolicy.LATEST_SNAPSHOT``
- ``KVGroup`` with sliding ``window`` or ``LoopShareBinding.local_sliding_window``
  -> ``TransferPolicy.SLIDING_TAIL``

When transferring over TCP/gRPC, optionally applies a :class:`~ayaka.kvcache.codecs.HostCodec`
(``fp8`` or ``wht_int4``) whenever the codec supports that group's spec; over RDMA/NVLink or
in-process links, keeps raw uncompressed layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from ayaka.kvcache.codecs import HostCodec, RawHostCodec, resolve_host_codec
from ayaka.kvcache.sealkv import SealKVSpec
from ayaka.kvcache.storage.spec import (
    KVGroup,
    LatentKVGroup,
    RecurrentStateGroup,
    SparseIndexGroup,
)
from ayaka.utils.math_utils import div_ceil
from ayaka.utils.validation import require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "GroupTransferPlan",
    "TransferPlan",
    "TransferPlanner",
    "TransferPolicy",
    "TransportKind",
]

type CacheGroup = KVGroup | LatentKVGroup | SparseIndexGroup | RecurrentStateGroup | SealKVSpec


class TransferPolicy(StrEnum):
    """Per-group payload selection strategy for P -> D KV transfer."""

    FULL_SUFFIX = "full_suffix"
    LATEST_SNAPSHOT = "latest_snapshot"
    SLIDING_TAIL = "sliding_tail"


class TransportKind(StrEnum):
    """Physical/logical link used to transfer KV payloads between P and D nodes."""

    RDMA = "rdma"
    NVLINK = "nvlink"
    TCP = "tcp"
    GRPC = "grpc"
    IN_PROCESS = "in_process"


@dataclass(frozen=True, slots=True)
class GroupTransferPlan:
    """Transfer slice and wire codec chosen for one cache group."""

    group_index: int
    policy: TransferPolicy
    block_indices: tuple[int, ...]
    codec_name: str
    estimated_bytes: int


@dataclass(frozen=True, slots=True)
class TransferPlan:
    """Complete per-group transfer plan for one disaggregated request."""

    request_id: str
    prompt_tokens: int
    prefix_cached_tokens: int
    transport: TransportKind
    group_plans: tuple[GroupTransferPlan, ...]
    total_bytes: int


class TransferPlanner:
    """Builds :class:`TransferPlan` objects from model cache group specs without importing torch."""

    def __init__(
        self,
        groups: Sequence[CacheGroup],
        *,
        transport: TransportKind = TransportKind.IN_PROCESS,
        wire_codec: HostCodec | str | None = None,
    ) -> None:
        if not groups:
            raise ValueError("TransferPlanner requires at least one cache group")
        self._groups: tuple[CacheGroup, ...] = tuple(groups)
        self._transport = transport
        self._wire_codec: HostCodec = resolve_host_codec(wire_codec)
        self._raw_codec = RawHostCodec()

    @property
    def transport(self) -> TransportKind:
        """Configured link transport kind."""
        return self._transport

    @property
    def wire_codec(self) -> HostCodec:
        """Codec used for eligible KV groups on bandwidth-constrained links (TCP/gRPC)."""
        return self._wire_codec

    def _select_codec(self, group: KVGroup | LatentKVGroup) -> HostCodec:
        if self._transport in (TransportKind.TCP, TransportKind.GRPC) and self._wire_codec.supports(
            group.spec
        ):
            return self._wire_codec
        return self._raw_codec

    def plan(
        self,
        request_id: str,
        *,
        prompt_tokens: int,
        prefix_cached_tokens: int = 0,
    ) -> TransferPlan:
        """Compute the minimal blocks/snapshots and wire codecs to ship from P-node to D-node."""
        prompt_len = require_int(prompt_tokens, "prompt_tokens", minimum=1)
        cached = require_int(prefix_cached_tokens, "prefix_cached_tokens", minimum=0)
        if cached > prompt_len:
            raise ValueError(
                f"prefix_cached_tokens ({cached}) cannot exceed prompt_tokens ({prompt_len})"
            )

        plans: list[GroupTransferPlan] = []
        total_bytes = 0

        for idx, group in enumerate(self._groups):
            if isinstance(group, RecurrentStateGroup):
                nbytes = group.spec.bytes_per_slot()
                plans.append(
                    GroupTransferPlan(
                        group_index=idx,
                        policy=TransferPolicy.LATEST_SNAPSHOT,
                        block_indices=(),
                        codec_name="raw",
                        estimated_bytes=nbytes,
                    )
                )
                total_bytes += nbytes
                continue

            if isinstance(group, SealKVSpec):
                total_blocks = div_ceil(prompt_len, group.block_size)
                cached_blocks = cached // group.block_size
                indices = tuple(range(cached_blocks, total_blocks))
                # Over RDMA/NVLink/TCP/gRPC, middle blocks are ALREADY sealed on VRAM:
                # ship sealed bytes 1:1 with zero re-encoding; keep Sink + Recent Window raw.
                sealed_start = group.sink_blocks
                sealed_end = max(sealed_start, total_blocks - group.window_blocks)
                raw_count = sum(1 for b in indices if b < sealed_start or b >= sealed_end)
                sealed_count = len(indices) - raw_count
                est = (
                    raw_count * group.raw_bytes_per_block()
                    + sealed_count * group.sealed_bytes_per_block()
                )
                plans.append(
                    GroupTransferPlan(
                        group_index=idx,
                        policy=TransferPolicy.FULL_SUFFIX,
                        block_indices=indices,
                        codec_name=group.codec,
                        estimated_bytes=est,
                    )
                )
                total_bytes += est
                continue

            block_size = group.spec.block_size
            total_blocks = div_ceil(prompt_len, block_size)
            cached_blocks = cached // block_size

            window_tokens: int | None = None
            if isinstance(group, KVGroup):
                if group.loop_binding is not None and group.loop_binding.local_sliding_window:
                    window_tokens = group.loop_binding.local_sliding_window
                elif group.spec.window is not None:
                    window_tokens = group.spec.window

            if window_tokens is not None:
                policy = TransferPolicy.SLIDING_TAIL
                tail_blocks = div_ceil(window_tokens, block_size)
                start_block = max(cached_blocks, total_blocks - tail_blocks)
            else:
                policy = TransferPolicy.FULL_SUFFIX
                start_block = cached_blocks

            indices = tuple(range(start_block, total_blocks))
            if isinstance(group, SparseIndexGroup):
                codec_name = group.spec.index_codec
                per_block = group.spec.bytes_per_block()
            else:
                codec = self._select_codec(group)
                codec_name = codec.name
                per_block = codec.encoded_block_bytes(group.spec)

            est = len(indices) * per_block
            plans.append(
                GroupTransferPlan(
                    group_index=idx,
                    policy=policy,
                    block_indices=indices,
                    codec_name=codec_name,
                    estimated_bytes=est,
                )
            )
            total_bytes += est

        return TransferPlan(
            request_id=request_id,
            prompt_tokens=prompt_len,
            prefix_cached_tokens=cached,
            transport=self._transport,
            group_plans=tuple(plans),
            total_bytes=total_bytes,
        )
