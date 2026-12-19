"""Tests for PR-19 multi-process layer-pipelined P/D workers, admission gate, and KVTransport."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import queue
from typing import Any

import numpy as np
import pytest

from ayaka.cluster.admission import DecodeAdmissionGate
from ayaka.cluster.pd_mutex_service import GrpcPDMutexClient, PDMutexCoordinatorServer
from ayaka.cluster.transport import (
    LayerKVChunk,
    ShmCompressedTransport,
    UcxRdmaTransport,
)
from ayaka.cluster.worker import (
    LayerPipelinedDecodeWorker,
    run_prefill_worker_subprocess,
)
from ayaka.core.errors import CapabilityError
from ayaka.kvcache.blocks import BlockPool


@pytest.mark.unit
def test_decode_admission_gate_backpressure_and_crash_recovery() -> None:
    pool = BlockPool(num_blocks=11)  # 10 usable blocks
    gate = DecodeAdmissionGate(pool, high_watermark=0.80, reservation_ttl_ms=500)

    r1 = gate.reserve("req-1", num_blocks=4, fence_epoch=1, now_ms=100)
    assert r1 is not None
    assert len(r1.block_ids) == 4
    assert pool.pinned_count == 4

    r2 = gate.reserve("req-2", num_blocks=4, fence_epoch=2, now_ms=110)
    assert r2 is not None
    assert pool.pinned_count == 8

    # Exceeds 80% high watermark -> backpressure rejection (None)
    r3 = gate.reserve("req-3", num_blocks=1, fence_epoch=3, now_ms=120)
    assert r3 is None

    # Commit req-1 unpins transfer guard; req-2 expires -> auto-freed & unpinned
    committed = gate.commit("req-1")
    assert committed == r1.block_ids
    reaped = gate.reap_expired(now_ms=700)
    assert reaped == 1
    assert pool.pinned_count == 0
    gate.close()


@pytest.mark.unit
def test_ucx_rdma_transport_raises_clear_capability_error() -> None:
    with pytest.raises(CapabilityError):
        UcxRdmaTransport(endpoint="127.0.0.1:9999")


@pytest.mark.unit
@pytest.mark.parametrize("codec_name", ["raw", "wht_int4"])
def test_two_os_process_pipelined_pd_handoff_parity(codec_name: str) -> None:
    pytest.importorskip("grpc")
    pytest.importorskip("torch")
    srv = PDMutexCoordinatorServer(bind_address="127.0.0.1:0")
    addr = srv.start()
    ctx = mp.get_context("spawn")
    out_q: Any = ctx.Queue()
    ack_ev = ctx.Event()

    prompt = [4, 8, 15, 16, 23, 42]
    num_layers = 4
    head_dim = 64

    d_client = GrpcPDMutexClient(addr)
    d_pool = BlockPool(num_blocks=16)
    d_transport = ShmCompressedTransport(codec=codec_name, use_cuda=False)
    d_worker = LayerPipelinedDecodeWorker(
        node_id="d-proc-0", mutex=d_client, pool=d_pool, transport=d_transport
    )
    proc = ctx.Process(
        target=run_prefill_worker_subprocess,
        args=(addr, codec_name, prompt, num_layers, head_dim, out_q, ack_ev),
    )
    try:
        # Pre-reserve headroom on Decode worker before Prefill process starts
        reserved = d_worker.reserve_for_request(
            "mp-req-1", prefill_node="p-proc-0", num_blocks=2, expected_fence=1, now_ms=90
        )
        assert reserved is not None
        assert d_pool.pinned_count == 2

        proc.start()
        status, msg, p_pinned_after = out_q.get(timeout=20.0)
        assert status == "ok"
        assert p_pinned_after == 0
        assert msg.first_token == int(sum(prompt) % 1000)

        received_layers = d_worker.accept_handoff_message(msg, now_ms=105)
        ack_ev.set()
        proc.join(timeout=10.0)
        assert proc.exitcode == 0
        assert received_layers is not None
        assert len(received_layers) == num_layers
        assert d_pool.pinned_count == 0

        # Verify exact reference reconstruction against same RNG seed
        rng = np.random.default_rng(2026)
        for l_idx in range(num_layers):
            ref_k = rng.standard_normal((1, 16, 4, head_dim), dtype=np.float32)
            ref_v = rng.standard_normal((1, 16, 4, head_dim), dtype=np.float32)
            got_k, got_v = received_layers[l_idx]
            cos_k = float(
                np.dot(ref_k.ravel(), got_k.ravel())
                / (np.linalg.norm(ref_k.ravel()) * np.linalg.norm(got_k.ravel()))
            )
            cos_v = float(
                np.dot(ref_v.ravel(), got_v.ravel())
                / (np.linalg.norm(ref_v.ravel()) * np.linalg.norm(got_v.ravel()))
            )
            min_cos = 0.9999 if codec_name == "raw" else 0.985
            assert cos_k >= min_cos
            assert cos_v >= min_cos
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
        d_worker.close(now_ms=300)
        d_transport.close()
        d_client.close()
        srv.stop()
        with contextlib.suppress(OSError, queue.Empty):
            out_q.close()


@pytest.mark.gpu
def test_shm_wht_int4_transport_uses_fused_cuda_kernels() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    tx = ShmCompressedTransport(codec="wht_int4", use_cuda=True)
    rx = ShmCompressedTransport(codec="wht_int4", use_cuda=True)
    try:
        rng = np.random.default_rng(1234)
        k = rng.standard_normal((2, 16, 4, 128), dtype=np.float32)
        v = rng.standard_normal((2, 16, 4, 128), dtype=np.float32)
        desc = tx.send_layer(LayerKVChunk("gpu-req", 7, 0, k, v, "wht_int4"))
        got = rx.recv_layer(desc)
        cos = float(
            np.dot(k.ravel(), got.k.ravel())
            / (np.linalg.norm(k.ravel()) * np.linalg.norm(got.k.ravel()))
        )
        assert cos >= 0.990
    finally:
        tx.close()
        rx.close()
