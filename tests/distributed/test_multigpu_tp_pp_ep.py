"""Tests for PR-20 Multi-GPU TP, PP, EP, and CUDA-Graph-safe Symmetric AllReduce."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("torch")

from ayaka.distributed.allreduce import SymmetricAllReduce
from ayaka.distributed.groups import EmulatedFabric, ParallelTopology
from ayaka.distributed.pipeline import PipelineStage, run_1f1b_pipeline
from ayaka.layers.parallel import (
    ColumnParallelLinear,
    ExpertParallelRouter,
    RowParallelLinear,
    partition_gqa_heads,
)


@pytest.mark.unit
def test_parallel_topology_and_gqa_head_replication() -> None:
    topo = ParallelTopology(tp_size=4, pp_size=2, dp_size=2, ep_size=4)
    assert topo.world_size == 16
    c = topo.coords_of(5)
    assert (c.tp_rank, c.dp_rank, c.pp_rank) == (1, 1, 0)
    assert topo.tp_peers(5) == (4, 5, 6, 7)
    assert topo.pp_peers(5) == (5, 13)

    # GQA with H_kv=2 across TP=4 replicates KV heads cleanly
    part = partition_gqa_heads(16, 2, tp_size=4, tp_rank=3)
    assert part.local_q_heads == 4
    assert part.local_kv_heads == 1
    assert part.kv_head_start == 1
    assert part.kv_replicated


@pytest.mark.unit
@pytest.mark.parametrize("tp_size", [2, 4])
def test_tensor_parallel_mlp_matches_single_device_greedy_parity(tp_size: int) -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    batch, hidden, inter, vocab = 4, 64, 128, 32
    x = torch.randn((batch, hidden), dtype=torch.float32)
    w_up = torch.randn((inter, hidden), dtype=torch.float32) * 0.1
    b_up = torch.randn((inter,), dtype=torch.float32) * 0.05
    w_down = torch.randn((hidden, inter), dtype=torch.float32) * 0.1
    b_down = torch.randn((hidden,), dtype=torch.float32) * 0.05
    w_lm = torch.randn((vocab, hidden), dtype=torch.float32) * 0.1

    # TP=1 reference
    h_ref = torch.nn.functional.silu(torch.nn.functional.linear(x, w_up, b_up))
    y_ref = torch.nn.functional.linear(h_ref, w_down, b_down)
    tokens_ref = torch.argmax(torch.nn.functional.linear(y_ref, w_lm), dim=-1).tolist()

    # TP=N emulated multi-rank execution
    fabric = EmulatedFabric(tp_size)

    def _run_rank(rank: int) -> tuple[object, list[int]]:
        grp = fabric.group(rank)
        col = ColumnParallelLinear(hidden, inter, collectives=grp, bias=True)
        row = RowParallelLinear(inter, hidden, collectives=grp, bias=True)
        col.load_sharded_weight(w_up, b_up)
        row.load_sharded_weight(w_down, b_down)
        h_local = torch.nn.functional.silu(col(x))
        y_tp = row(h_local)
        toks = torch.argmax(torch.nn.functional.linear(y_tp, w_lm), dim=-1).tolist()
        return y_tp, toks

    with ThreadPoolExecutor(max_workers=tp_size) as pool:
        results = list(pool.map(_run_rank, range(tp_size)))

    for y_tp, toks in results:
        assert toks == tokens_ref
        assert torch.allclose(y_tp, y_ref, atol=1e-4, rtol=1e-4)  # type: ignore[arg-type]


@pytest.mark.unit
def test_pipeline_parallel_1f1b_matches_sequential_reference() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    w0 = torch.randn((32, 32), dtype=torch.float32) * 0.1
    w1 = torch.randn((32, 32), dtype=torch.float32) * 0.1
    mbs = [torch.randn((2, 32), dtype=torch.float32) for _ in range(4)]

    refs = [torch.relu(torch.relu(mb @ w0) @ w1) for mb in mbs]

    fabric = EmulatedFabric(2)
    stages = [
        PipelineStage(
            stage_id=0,
            num_stages=2,
            collectives=fabric.group(0),
            forward_fn=lambda t: torch.relu(t @ w0),
        ),
        PipelineStage(
            stage_id=1,
            num_stages=2,
            collectives=fabric.group(1),
            forward_fn=lambda t: torch.relu(t @ w1),
        ),
    ]
    res = run_1f1b_pipeline(stages, mbs)
    assert res.num_stages == 2
    assert res.num_microbatches == 4
    for got, ref in zip(res.outputs, refs, strict=True):
        assert torch.allclose(got, ref, atol=1e-5)


@pytest.mark.unit
def test_expert_parallel_all_to_all_matches_local_moe() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(19)
    num_experts, hidden = 4, 32
    expert_w = [
        torch.randn((hidden, hidden), dtype=torch.float32) * 0.1 for _ in range(num_experts)
    ]

    def _expert_fn(eid: int, inp: object) -> object:
        return torch.nn.functional.silu(inp @ expert_w[eid])  # type: ignore[operator]

    # 2 ranks each holding 6 tokens routed across all 4 experts
    inputs = [torch.randn((6, hidden), dtype=torch.float32) for _ in range(2)]
    eids = [
        torch.tensor([0, 2, 1, 3, 2, 0], dtype=torch.int64),
        torch.tensor([3, 1, 0, 2, 1, 3], dtype=torch.int64),
    ]

    refs = []
    for r in range(2):
        out = torch.zeros_like(inputs[r])
        for i in range(6):
            e = int(eids[r][i].item())
            out[i] = _expert_fn(e, inputs[r][i : i + 1])[0]  # type: ignore[index]
        refs.append(out)

    fabric = EmulatedFabric(2)

    def _run_ep(rank: int) -> object:
        router = ExpertParallelRouter(num_experts=num_experts, collectives=fabric.group(rank))
        return router.dispatch_and_combine(inputs[rank], eids[rank], _expert_fn)  # type: ignore[arg-type]

    with ThreadPoolExecutor(max_workers=2) as pool:
        got = list(pool.map(_run_ep, range(2)))

    for g, ref in zip(got, refs, strict=True):
        assert torch.allclose(g, ref, atol=1e-5)  # type: ignore[arg-type]


@pytest.mark.gpu
@pytest.mark.parametrize("world_size", [2, 4])
def test_cuda_symm_allreduce_1shot_is_cuda_graph_safe(world_size: int) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels
    from ayaka.ops.collectives import SingleDeviceCollectives

    if not kernels.is_available():
        pytest.skip("ayaka_cuda_kernels not built")

    torch.manual_seed(101)
    device = torch.device("cuda")
    peers = [torch.randn((8, 512), dtype=torch.bfloat16, device=device) for _ in range(world_size)]
    out = torch.empty_like(peers[0])
    ar = SymmetricAllReduce(fallback_group=SingleDeviceCollectives())

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ar.reduce_peers_into(peers, out)
    g.replay()
    torch.cuda.synchronize()

    ref = sum(p.float() for p in peers)
    max_err = (out.float() - ref).abs().max().item()
    assert max_err < 3e-2, f"world_size={world_size} max_err={max_err}"
