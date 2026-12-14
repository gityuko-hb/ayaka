"""Layer-wise pipelined Prefill and Decode workers for multi-process P/D disaggregation."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ayaka.cluster.admission import DecodeAdmissionGate
from ayaka.cluster.pd_roles import DecodeRoleCoordinator, PrefillRoleCoordinator
from ayaka.cluster.transport import (
    LayerKVChunk,
    ShmChunkDescriptor,
    ShmCompressedTransport,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from ayaka.cluster.pd_mutex import PDMutex
    from ayaka.kvcache.blocks import BlockPool

__all__ = [
    "LayerPipelinedDecodeWorker",
    "LayerPipelinedPrefillWorker",
    "PipelinedHandoffMessage",
    "run_prefill_worker_subprocess",
]


@dataclass(frozen=True, slots=True)
class PipelinedHandoffMessage:
    """Control message sent from Prefill worker to Decode worker for a handoff."""

    request_id: str
    prefill_node: str
    decode_node: str
    fence_epoch: int
    handoff_lease_id: int
    handoff_fence_epoch: int
    handoff_expires_at_ms: int
    prompt_tokens: tuple[int, ...]
    first_token: int
    layer_descriptors: tuple[ShmChunkDescriptor, ...]


class LayerPipelinedPrefillWorker:
    """Prefill worker overlapping layer ``l`` KV shipping with layer ``l + 1`` compute."""

    def __init__(
        self,
        *,
        node_id: str,
        mutex: PDMutex,
        pools: Sequence[BlockPool],
        transport: ShmCompressedTransport,
        handoff_ttl_ms: int = 2000,
        pin_ttl_ms: int = 2000,
    ) -> None:
        self._node_id = node_id
        self._coordinator = PrefillRoleCoordinator(
            node_id, mutex, pools, handoff_ttl_ms=handoff_ttl_ms, pin_ttl_ms=pin_ttl_ms
        )
        self._transport = transport
        self._tx_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"ayaka-tx-{node_id}")

    @property
    def coordinator(self) -> PrefillRoleCoordinator:
        return self._coordinator

    def run_pipelined_prefill(
        self,
        *,
        request_id: str,
        decode_node: str,
        prompt_tokens: Sequence[int],
        num_layers: int,
        block_ids_per_group: Sequence[Sequence[int]],
        compute_layer_fn: Callable[[int], tuple[NDArray[np.float32], NDArray[np.float32]]],
        sample_first_token_fn: Callable[[], int],
        now_ms: int,
        on_layer_shipped: Callable[[ShmChunkDescriptor], None] | None = None,
    ) -> PipelinedHandoffMessage:
        """Compute layers ``0..L-1`` while shipping each finished layer asynchronously."""
        rec = self._coordinator.begin_prefill(request_id, now_ms=now_ms)
        fence_epoch = rec.fence_epoch

        futures: list[Future[ShmChunkDescriptor]] = []
        for layer_idx in range(num_layers):
            k_layer, v_layer = compute_layer_fn(layer_idx)
            chunk = LayerKVChunk(
                request_id=request_id,
                fence_epoch=fence_epoch,
                layer_idx=layer_idx,
                k=k_layer,
                v=v_layer,
                codec_name=self._transport.codec_name,
            )

            def _ship(c: LayerKVChunk = chunk) -> ShmChunkDescriptor:
                desc = self._transport.send_layer(c)
                if on_layer_shipped is not None:
                    on_layer_shipped(desc)
                return desc

            futures.append(self._tx_pool.submit(_ship))

        first_token = int(sample_first_token_fn())
        self._coordinator.stage_transfer(
            request_id,
            decode_node=decode_node,
            block_ids_per_group=block_ids_per_group,
            first_token=first_token,
            now_ms=now_ms + 1,
        )
        descriptors = tuple(f.result() for f in futures)
        handed = self._coordinator.complete_handoff(
            request_id, decode_ttl_ms=2000, now_ms=now_ms + 2
        )
        return PipelinedHandoffMessage(
            request_id=request_id,
            prefill_node=self._node_id,
            decode_node=decode_node,
            fence_epoch=fence_epoch,
            handoff_lease_id=handed.lease_id,
            handoff_fence_epoch=handed.fence_epoch,
            handoff_expires_at_ms=handed.expires_at_ms,
            prompt_tokens=tuple(int(t) for t in prompt_tokens),
            first_token=first_token,
            layer_descriptors=descriptors,
        )

    def close(self, *, now_ms: int) -> None:
        self._coordinator.close(now_ms=now_ms)
        self._tx_pool.shutdown(wait=True)


class LayerPipelinedDecodeWorker:
    """Decode worker enforcing pre-admission headroom, fenced layer reception, and handoff."""

    def __init__(
        self,
        *,
        node_id: str,
        mutex: PDMutex,
        pool: BlockPool,
        transport: ShmCompressedTransport,
        high_watermark: float = 0.85,
    ) -> None:
        self._node_id = node_id
        self._mutex = mutex
        self._coordinator = DecodeRoleCoordinator(node_id, mutex)
        self._admission = DecodeAdmissionGate(pool, high_watermark=high_watermark)
        self._transport = transport
        self._layers: dict[str, dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]]] = {}

    @property
    def admission(self) -> DecodeAdmissionGate:
        return self._admission

    def reserve_for_request(
        self,
        request_id: str,
        *,
        prefill_node: str,
        num_blocks: int,
        expected_fence: int,
        now_ms: int,
    ) -> tuple[int, ...] | None:
        """Reserve D-node KV headroom before P-node begins prefill."""
        res = self._admission.reserve(
            request_id, num_blocks=num_blocks, fence_epoch=expected_fence, now_ms=now_ms
        )
        if res is None:
            return None
        self._coordinator.bootstrap(
            request_id, prefill_node=prefill_node, expected_fence=expected_fence
        )
        self._layers[request_id] = {}
        return res.block_ids

    def ingest_layer(self, descriptor: ShmChunkDescriptor, *, now_ms: int) -> bool:
        """Receive and decode one fenced layer chunk; rejects stale fence epochs."""
        chunk = self._transport.recv_layer(descriptor)
        bucket = self._layers.get(chunk.request_id)
        if bucket is None:
            return False
        bucket[chunk.layer_idx] = (chunk.k, chunk.v)
        return True

    def accept_handoff_message(
        self, msg: PipelinedHandoffMessage, *, now_ms: int
    ) -> dict[int, tuple[NDArray[np.float32], NDArray[np.float32]]] | None:
        """Ingest any remaining layer descriptors, verify new fence, and commit headroom."""
        bucket = self._layers.get(msg.request_id)
        if bucket is None:
            return None
        for desc in msg.layer_descriptors:
            if desc.layer_idx not in bucket:
                if desc.fence_epoch != msg.fence_epoch:
                    self._admission.abort(msg.request_id)
                    self._layers.pop(msg.request_id, None)
                    return None
                chunk = self._transport.recv_layer(desc)
                bucket[chunk.layer_idx] = (chunk.k, chunk.v)

        from ayaka.cluster.pd_mutex import LeaseHandle, LockScope

        key = (LockScope.REQUEST_HANDOFF, msg.request_id)
        if not self._mutex.verify_fence(key, self._node_id, msg.handoff_fence_epoch, now_ms):
            self._admission.abort(msg.request_id)
            self._layers.pop(msg.request_id, None)
            return None

        self._admission.commit(msg.request_id)
        handle = LeaseHandle(
            lease_id=msg.handoff_lease_id,
            key=key,
            owner_id=self._node_id,
            fence_epoch=msg.handoff_fence_epoch,
            expires_at_ms=msg.handoff_expires_at_ms,
        )
        self._mutex.release(handle.lease_id, self._node_id, handle.fence_epoch, now_ms + 1)
        return self._layers.pop(msg.request_id)

    def close(self, *, now_ms: int) -> None:
        self._admission.close()
        self._coordinator.close(now_ms=now_ms)
        self._layers.clear()


def run_prefill_worker_subprocess(
    coord_addr: str,
    codec_name: str,
    prompt_tokens: list[int],
    num_layers: int,
    head_dim: int,
    out_q: Any,
    ack_ev: Any,
    *,
    seed: int = 2026,
    use_cuda: bool = False,
) -> None:
    """Spawnable OS-process entrypoint for a disaggregated Prefill worker."""
    from ayaka.cluster.pd_mutex_service import GrpcPDMutexClient
    from ayaka.kvcache.blocks import BlockPool

    client = GrpcPDMutexClient(coord_addr)
    pool = BlockPool(num_blocks=16)
    bids = [pool.allocate() for _ in range(2)]
    transport = ShmCompressedTransport(codec=codec_name, use_cuda=use_cuda)
    worker = LayerPipelinedPrefillWorker(
        node_id="p-proc-0", mutex=client, pools=[pool], transport=transport
    )
    try:
        rng = np.random.default_rng(seed)
        layer_kv = [
            (
                rng.standard_normal((1, 16, 4, head_dim), dtype=np.float32),
                rng.standard_normal((1, 16, 4, head_dim), dtype=np.float32),
            )
            for _ in range(num_layers)
        ]
        msg = worker.run_pipelined_prefill(
            request_id="mp-req-1",
            decode_node="d-proc-0",
            prompt_tokens=prompt_tokens,
            num_layers=num_layers,
            block_ids_per_group=[bids],
            compute_layer_fn=lambda idx: layer_kv[idx],
            sample_first_token_fn=lambda: int(sum(prompt_tokens) % 1000),
            now_ms=100,
        )
        out_q.put(("ok", msg, pool.pinned_count))
        ack_ev.wait(timeout=15.0)
    finally:
        worker.close(now_ms=200)
        transport.close()
        client.close()
