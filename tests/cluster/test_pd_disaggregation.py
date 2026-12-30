"""2-worker Prefill/Decode disaggregation tests: TransferPlanner, greedy parity, and pin cleanup."""

from __future__ import annotations

import numpy as np
import pytest

from ayaka.cluster.pd_mutex import InProcessPDMutex
from ayaka.cluster.pd_roles import (
    ClusterRole,
    DecodeRoleCoordinator,
    KVTransferPayload,
    PrefillRoleCoordinator,
)
from ayaka.cluster.transfer import TransferPlanner, TransferPolicy, TransportKind
from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.blocks import BlockPool
from ayaka.kvcache.storage.spec import (
    KVGroup,
    KVSpec,
    LatentKVGroup,
    LatentKVSpec,
    LoopShareBinding,
    RecurrentStateGroup,
    RecurrentStateSpec,
    SparseIndexGroup,
    SparseIndexSpec,
)
from ayaka.utils.dtypes import DType

pytestmark = pytest.mark.unit


class _ToyDeterministicLM:
    """Deterministic single-head causal attention toy model for exact Fused vs P/D parity."""

    def __init__(self, vocab_size: int = 64, dim: int = 16, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self._embed = rng.standard_normal((vocab_size, dim)).astype(np.float32) * 0.25
        self._wk = rng.standard_normal((dim, dim)).astype(np.float32) * 0.25
        self._wv = rng.standard_normal((dim, dim)).astype(np.float32) * 0.25
        self._wq = rng.standard_normal((dim, dim)).astype(np.float32) * 0.25
        self._lm_head = rng.standard_normal((dim, vocab_size)).astype(np.float32) * 0.25

    def prefill(self, tokens: tuple[int, ...]) -> tuple[np.ndarray, int]:
        x = self._embed[list(tokens)]  # [T, D]
        k = x @ self._wk
        v = x @ self._wv
        kv = np.stack([k, v], axis=0)  # [2, T, D]
        q_last = x[-1] @ self._wq
        next_tok = self._attend_and_sample(q_last, kv)
        return kv, next_tok

    def decode_step(self, token: int, kv: np.ndarray) -> tuple[np.ndarray, int]:
        x = self._embed[token : token + 1]  # [1, D]
        k_new = x @ self._wk
        v_new = x @ self._wv
        k_all = np.concatenate([kv[0], k_new], axis=0)
        v_all = np.concatenate([kv[1], v_new], axis=0)
        kv_next = np.stack([k_all, v_all], axis=0)
        q = x[0] @ self._wq
        next_tok = self._attend_and_sample(q, kv_next)
        return kv_next, next_tok

    def _attend_and_sample(self, q: np.ndarray, kv: np.ndarray) -> int:
        k, v = kv[0], kv[1]
        scores = (k @ q) / np.sqrt(k.shape[-1])
        scores = scores - float(np.max(scores))
        probs = np.exp(scores)
        probs = probs / float(np.sum(probs))
        ctx = probs @ v
        logits = ctx @ self._lm_head
        return int(np.argmax(logits))


def test_transfer_planner_selects_policy_and_codec_per_storage_spec() -> None:
    """Verify FULL_SUFFIX, LATEST_SNAPSHOT, SLIDING_TAIL, and wire codec selection."""
    kv_full = KVGroup(
        (0, 1),
        KVSpec(2, 4, 64, block_size=16, dtype=DType.BF16, layout=KVLayoutKind.NHD),
    )
    kv_sliding = KVGroup(
        (2,),
        KVSpec(1, 4, 64, block_size=16, dtype=DType.BF16, layout=KVLayoutKind.NHD, window=32),
    )
    mla = LatentKVGroup(
        (3,),
        LatentKVSpec(1, kv_lora_rank=64, qk_rope_head_dim=32, block_size=16, dtype=DType.BF16),
    )
    sparse = SparseIndexGroup(
        (4,),
        SparseIndexSpec(1, 4, 64, block_size=16, index_codec="sphere_int4"),
        coupled_with=0,
    )
    recurrent = RecurrentStateGroup(
        (5,),
        RecurrentStateSpec(1, 4, 32, 32, conv_dim=64, conv_kernel_size=4),
    )
    loop_pass2 = KVGroup(
        (6,),
        KVSpec(1, 4, 64, block_size=16, dtype=DType.BF16, layout=KVLayoutKind.NHD),
        loop_binding=LoopShareBinding(source_group_index=0, num_loops=2, local_sliding_window=32),
    )
    groups = (kv_full, kv_sliding, mla, sparse, recurrent, loop_pass2)

    tcp_planner = TransferPlanner(groups, transport=TransportKind.TCP, wire_codec="wht_int4")
    plan_tcp = tcp_planner.plan("req-1", prompt_tokens=80, prefix_cached_tokens=16)

    assert plan_tcp.group_plans[0].policy is TransferPolicy.FULL_SUFFIX
    assert plan_tcp.group_plans[0].block_indices == (1, 2, 3, 4)
    assert plan_tcp.group_plans[0].codec_name == "wht_int4"

    assert plan_tcp.group_plans[1].policy is TransferPolicy.SLIDING_TAIL
    assert plan_tcp.group_plans[1].block_indices == (3, 4)
    assert plan_tcp.group_plans[1].codec_name == "wht_int4"

    # LatentKVSpec is never silently compressed with WHT-INT4; falls back to lossless raw.
    assert plan_tcp.group_plans[2].policy is TransferPolicy.FULL_SUFFIX
    assert plan_tcp.group_plans[2].codec_name == "raw"

    assert plan_tcp.group_plans[3].policy is TransferPolicy.FULL_SUFFIX
    assert plan_tcp.group_plans[3].codec_name == "sphere_int4"

    assert plan_tcp.group_plans[4].policy is TransferPolicy.LATEST_SNAPSHOT
    assert plan_tcp.group_plans[4].block_indices == ()
    assert plan_tcp.group_plans[4].codec_name == "raw"

    assert plan_tcp.group_plans[5].policy is TransferPolicy.SLIDING_TAIL
    assert plan_tcp.group_plans[5].block_indices == (3, 4)

    # RDMA/NVLink always stays raw and transfers more bytes than WHT-INT4 TCP.
    rdma_planner = TransferPlanner(groups, transport=TransportKind.RDMA, wire_codec="wht_int4")
    plan_rdma = rdma_planner.plan("req-1", prompt_tokens=80, prefix_cached_tokens=16)
    assert plan_rdma.group_plans[0].codec_name == "raw"
    assert plan_tcp.total_bytes < plan_rdma.total_bytes


def test_two_worker_pd_disaggregation_matches_fused_greedy_tokens_and_unpins() -> None:
    """2-worker in-process P/D emits identical greedy tokens to 1-worker Fused with 0 pin leaks."""
    model = _ToyDeterministicLM(vocab_size=64, dim=16, seed=42)
    prompts = [
        ("req-a", (3, 7, 11, 19, 23, 29, 31, 37, 41)),
        ("req-b", (5, 10, 15, 20, 25, 30)),
        ("req-c", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)),
    ]
    decode_steps = 8

    # 1. Baseline 1-worker FUSED execution.
    assert ClusterRole.FUSED == "fused"
    fused_outputs: dict[str, list[int]] = {}
    for req_id, prompt in prompts:
        kv, tok = model.prefill(prompt)
        emitted = [tok]
        for _ in range(decode_steps - 1):
            kv, tok = model.decode_step(tok, kv)
            emitted.append(tok)
        fused_outputs[req_id] = emitted

    # 2. 2-worker P/D disaggregated execution coordinated by PDMutex.
    spec = KVSpec(1, 1, 16, block_size=4, dtype=DType.FP32, layout=KVLayoutKind.NHD)
    planner = TransferPlanner((KVGroup((0,), spec),), transport=TransportKind.IN_PROCESS)
    mutex = InProcessPDMutex(tick_ms=10)
    p_pool = BlockPool(32)
    d_pool = BlockPool(32)
    p_coord = PrefillRoleCoordinator("p-worker-0", mutex, (p_pool,))
    d_coord = DecodeRoleCoordinator("d-worker-0", mutex)

    now_ms = 1000
    pd_outputs: dict[str, list[int]] = {}
    for req_id, prompt in prompts:
        p_coord.begin_prefill(req_id, now_ms=now_ms)
        num_blks = (len(prompt) + 3) // 4
        p_blocks = [p_pool.allocate() for _ in range(num_blks)]
        kv, first_tok = model.prefill(prompt)

        fence = p_coord.stage_transfer(
            req_id,
            decode_node=d_coord.node_id,
            block_ids_per_group=(p_blocks,),
            first_token=first_tok,
            now_ms=now_ms + 5,
        )
        assert p_pool.pinned_count == num_blks

        d_coord.bootstrap(req_id, prefill_node=p_coord.node_id, expected_fence=fence)
        plan = planner.plan(req_id, prompt_tokens=len(prompt))

        # Stale fence packet must be rejected by D-node.
        stale_payload = KVTransferPayload(
            request_id=req_id,
            prefill_node=p_coord.node_id,
            fence_epoch=fence + 99,
            prompt_tokens=prompt,
            first_token=first_tok,
            kv_by_group=(kv.copy(),),
            transfer_plan=plan,
        )
        assert not d_coord.receive_kv(stale_payload, now_ms=now_ms + 10)

        # Valid fenced packet accepted, handoff P -> D completes and unpins P-node pool.
        payload = KVTransferPayload(
            request_id=req_id,
            prefill_node=p_coord.node_id,
            fence_epoch=fence,
            prompt_tokens=prompt,
            first_token=first_tok,
            kv_by_group=(kv.copy(),),
            transfer_plan=plan,
        )
        assert d_coord.receive_kv(payload, now_ms=now_ms + 12)
        d_handle = p_coord.complete_handoff(req_id, now_ms=now_ms + 15)
        assert p_pool.pinned_count == 0
        p_pool.free_chain(p_blocks)

        assert d_coord.accept_handoff(req_id, d_handle, now_ms=now_ms + 16)
        ready = d_coord.payload_of(req_id)
        assert ready is not None

        d_blocks = [d_pool.allocate() for _ in range(num_blks + 2)]
        d_kv = ready.kv_by_group[0]
        tok = ready.first_token
        emitted = [tok]
        for _ in range(decode_steps - 1):
            d_kv, tok = model.decode_step(tok, d_kv)
            emitted.append(tok)
        pd_outputs[req_id] = emitted
        d_coord.finish_request(req_id, now_ms=now_ms + 30)
        d_pool.free_chain(d_blocks)
        now_ms += 50

    assert pd_outputs == fused_outputs

    # 3. Simulate abrupt disconnect mid-transfer -> close() guarantees pinned_count == 0.
    p_coord.begin_prefill("req-disconnect", now_ms=now_ms)
    dangling = [p_pool.allocate(), p_pool.allocate()]
    p_coord.stage_transfer(
        "req-disconnect",
        decode_node=d_coord.node_id,
        block_ids_per_group=(dangling,),
        first_token=1,
        now_ms=now_ms + 5,
    )
    assert p_pool.pinned_count == 2
    p_coord.close(now_ms=now_ms + 10)
    d_coord.close(now_ms=now_ms + 10)
    p_pool.free_chain(dangling)

    assert p_pool.pinned_count == 0
    assert d_pool.pinned_count == 0
    assert mutex.active_leases == 0
    p_pool.check_integrity()
    d_pool.check_integrity()


def test_cuda_ipc_copy_peer_blocks_handles_slices_and_tensor_indices() -> None:
    torch = pytest.importorskip("torch")
    from ayaka.cluster.transport import CudaIpcTransport

    transport = object.__new__(CudaIpcTransport)
    transport._src_device = 0
    transport._dst_device = 0

    src = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            [[11.0, 12.0], [13.0, 14.0], [15.0, 16.0], [17.0, 18.0]],
        ]
    )
    dst_slice = torch.zeros_like(src)
    transport.copy_peer_blocks(src, dst_slice, slice(0, 2), slice(0, 2))
    expected_slice = torch.zeros_like(src)
    expected_slice[:, 0:2] = src[:, 0:2]
    torch.testing.assert_close(dst_slice, expected_slice)

    # Permuted tensor indices must mutate dst_pool_k in place rather than a temporary copy.
    dst_tensor = torch.zeros_like(src)
    src_ids = torch.tensor([2, 0], dtype=torch.int64)
    dst_ids = torch.tensor([1, 3], dtype=torch.int64)
    transport.copy_peer_blocks(src, dst_tensor, src_ids, dst_ids)
    assert float(dst_tensor.abs().sum().item()) > 0.0
    torch.testing.assert_close(dst_tensor[:, 1], src[:, 2])
    torch.testing.assert_close(dst_tensor[:, 3], src[:, 0])
    torch.testing.assert_close(dst_tensor[:, 0], torch.zeros(2, 2))
    torch.testing.assert_close(dst_tensor[:, 2], torch.zeros(2, 2))

    # Empty sequence/tensor is a clean no-op; mismatched lengths raise ValueError.
    transport.copy_peer_blocks(src, dst_tensor, [], [])
    with pytest.raises(ValueError, match="equal length"):
        transport.copy_peer_blocks(src, dst_tensor, torch.tensor([0, 1]), torch.tensor([0]))


@pytest.mark.gpu
def test_cuda_ipc_copy_peer_blocks_gpu_tensor_indices() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU CudaIpcTransport copy test")
    from ayaka.cluster.transport import CudaIpcTransport

    transport = object.__new__(CudaIpcTransport)
    transport._src_device = 0
    transport._dst_device = 0

    src = torch.arange(2 * 4 * 2, dtype=torch.float32, device="cuda").reshape(2, 4, 2) + 1.0
    dst = torch.zeros_like(src)
    stream = torch.cuda.Stream(device=0)
    src_ids = torch.tensor([3, 1], dtype=torch.int64, device="cuda")
    dst_ids = torch.tensor([2, 0], dtype=torch.int64, device="cuda")
    transport.copy_peer_blocks(src, dst, src_ids, dst_ids, stream=stream)
    torch.cuda.synchronize()

    torch.testing.assert_close(dst[:, 2], src[:, 3])
    torch.testing.assert_close(dst[:, 0], src[:, 1])
    torch.testing.assert_close(dst[:, 1], torch.zeros(2, 2, device="cuda"))
    torch.testing.assert_close(dst[:, 3], torch.zeros(2, 2, device="cuda"))


@pytest.mark.gpu
@pytest.mark.parametrize("use_tensor", [False, True])
@pytest.mark.parametrize("pass_stream", [False, True])
def test_cuda_ipc_copy_peer_blocks_gpu_stream_ordering(use_tensor: bool, pass_stream: bool) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU CudaIpcTransport stream-ordering test")
    from ayaka.cluster.transport import CudaIpcTransport

    transport = object.__new__(CudaIpcTransport)
    transport._src_device = 0
    transport._dst_device = 0

    # Large enough producer work to expose cross-stream races when stream=None.
    big = torch.randn((256, 256), device="cuda", dtype=torch.float32)
    src_ids: object = (
        torch.tensor([3, 1, 2, 0], dtype=torch.int64, device="cuda") if use_tensor else slice(0, 4)
    )
    dst_ids: object = (
        torch.tensor([2, 0, 3, 1], dtype=torch.int64, device="cuda") if use_tensor else slice(0, 4)
    )

    for step in range(10):
        src = torch.zeros((2, 4, 64), dtype=torch.float32, device="cuda")
        dst = torch.full_like(src, -1.0)
        # Queue heavy work followed by in-place update on the current stream.
        val = (big @ big).mean() * 0.0 + float(step + 1)
        src.fill_(1.0)
        src.mul_(val)
        cur = torch.cuda.current_stream() if pass_stream else None
        transport.copy_peer_blocks(src, dst, src_ids, dst_ids, stream=cur)
        # Immediately verify on the current stream (no manual sync before read).
        observed = dst.clone()
        torch.cuda.synchronize()
        expected = torch.full_like(src, float(step + 1))
        torch.testing.assert_close(observed, expected)
