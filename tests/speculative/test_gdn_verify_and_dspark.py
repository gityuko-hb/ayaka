"""Unit and GPU tests for Wave 2: GDN factor-buffer verify/commit, Suffix Automaton, DSpark-GDN."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from ayaka.kvcache.state_verify import (
    LinearVerifyScratch,
    factor_bytes_per_token,
    snapshot_bytes_per_token,
)
from ayaka.kvcache.storage.spec import RecurrentStateSpec
from ayaka.ops.backends.torch.linear_attention import (
    gated_delta_commit_factors,
    gated_delta_rule,
    gated_delta_verify_factor,
)
from ayaka.speculative.confidence import (
    DSparkGDNController,
    DSparkGDNCostModel,
    SequentialTempCalibrator,
    expected_calibration_error,
)
from ayaka.speculative.suffix import SuffixAutomatonProposer
from ayaka.utils.dtypes import DType


@pytest.mark.unit
def test_qwen38_27b_factor_scratch_is_63x_smaller_than_snapshot() -> None:
    spec = RecurrentStateSpec(
        num_layers=48,
        num_v_heads=48,
        key_head_dim=128,
        value_head_dim=128,
        conv_dim=10240,
        conv_kernel_size=4,
        state_dtype=DType.FP32,
        conv_dtype=DType.BF16,
    )
    assert spec.supports_verify is True
    factor_b = factor_bytes_per_token(spec)
    snap_b = snapshot_bytes_per_token(spec)
    ratio = snap_b / factor_b
    assert ratio > 63.0, f"expected >63x compression vs fp32 snapshot, got {ratio:.2f}x"
    # D = 8 draft tokens across 48 layers must fit well under 25 MiB (vs 1.125 GiB snapshot)
    assert (8 * factor_b) < 25 * 1024 * 1024


@pytest.mark.unit
def test_gdn_factor_verify_and_commit_matches_sequential_decode_on_cpu_chain_and_tree() -> None:
    torch.manual_seed(7)
    num_k_heads, num_v_heads, k_dim, v_dim = 2, 4, 16, 16
    scale = k_dim**-0.5

    # Build a 2-branch speculative tree of 5 nodes:
    #   node 0 (root, parent=-1)
    #   branch A: 0 -> 1 -> 2
    #   branch B: 0 -> 3 -> 4
    parents = torch.tensor([-1, 0, 1, 0, 3], dtype=torch.int32)
    q = torch.randn((5, num_k_heads, k_dim), dtype=torch.float32)
    k = torch.randn((5, num_k_heads, k_dim), dtype=torch.float32)
    v = torch.randn((5, num_v_heads, v_dim), dtype=torch.float32)
    g = -torch.rand((5, num_v_heads), dtype=torch.float32) * 0.5
    beta = torch.sigmoid(torch.randn((5, num_v_heads), dtype=torch.float32))

    s_init = torch.randn((3, num_v_heads, k_dim, v_dim), dtype=torch.float32)
    s_verify = s_init.clone()

    stash_u = torch.empty((5, num_v_heads, v_dim), dtype=torch.float32)
    stash_k = torch.empty((5, num_v_heads, k_dim), dtype=torch.float32)
    stash_g_cum = torch.empty((5, num_v_heads), dtype=torch.float32)
    stash_g = torch.empty((5, num_v_heads), dtype=torch.float32)
    out_verify = torch.empty((5, num_v_heads, v_dim), dtype=torch.float32)

    slots = torch.tensor([1], dtype=torch.int32)
    cu = torch.tensor([0, 5], dtype=torch.int32)

    gated_delta_verify_factor(
        q,
        k,
        v,
        g,
        beta,
        s_verify,
        slots,
        cu,
        parents,
        stash_u,
        stash_k,
        stash_g_cum,
        stash_g,
        scale=scale,
        use_qk_l2norm=True,
        out=out_verify,
    )
    # Live state MUST remain completely untouched by verification!
    assert torch.equal(s_verify, s_init)

    # Compare winning branch B = [0, 3, 4] against sequential non-speculative decode
    s_ref = s_init.clone()
    out_ref = torch.empty((3, num_v_heads, v_dim), dtype=torch.float32)
    path = [0, 3, 4]
    for step_idx, row in enumerate(path):
        gated_delta_rule(
            q[row : row + 1],
            k[row : row + 1],
            v[row : row + 1],
            g[row : row + 1],
            beta[row : row + 1],
            s_ref,
            slots,
            torch.tensor([0, 1], dtype=torch.int32),
            is_prefill=False,
            scale=scale,
            use_qk_l2norm=True,
            out=out_ref[step_idx : step_idx + 1],
        )
    torch.testing.assert_close(out_verify[path], out_ref, atol=1e-6, rtol=1e-6)

    # Commit branch B using replay oracle -> exact state match!
    s_replay = s_verify.clone()
    accepted_counts = torch.tensor([3], dtype=torch.int32)
    accepted_rows = torch.tensor([[0, 3, 4, 0, 0]], dtype=torch.int32)
    gated_delta_commit_factors(
        s_replay,
        slots,
        accepted_counts,
        accepted_rows,
        stash_u,
        stash_k,
        stash_g_cum,
        stash_g,
        mode="replay",
    )
    torch.testing.assert_close(s_replay[1], s_ref[1], atol=1e-6, rtol=1e-6)

    # Commit branch B using single-pass closed_form -> matches replay within fp32 precision!
    s_closed = s_verify.clone()
    gated_delta_commit_factors(
        s_closed,
        slots,
        accepted_counts,
        accepted_rows,
        stash_u,
        stash_k,
        stash_g_cum,
        stash_g,
        mode="closed_form",
    )
    torch.testing.assert_close(s_closed[1], s_ref[1], atol=1e-5, rtol=1e-5)

    # Verify LinearVerifyScratch delayed commit ledger
    spec = RecurrentStateSpec(
        num_layers=2,
        num_v_heads=num_v_heads,
        key_head_dim=k_dim,
        value_head_dim=v_dim,
        conv_dim=64,
        conv_kernel_size=4,
    )
    scratch = LinearVerifyScratch(spec, max_verify_rows=16, device="cpu")
    scratch.queue_commit(1, (0, 3, 4))
    assert scratch.has_pending(1)
    pending = scratch.pop_pending(1)
    assert pending is not None
    assert pending.accepted_rows == (0, 3, 4)
    assert not scratch.has_pending(1)


@pytest.mark.unit
def test_suffix_automaton_proposer_for_coding_agent_edits() -> None:
    from ayaka.core.types import RequestId

    proposer = SuffixAutomatonProposer(min_match=4, length_scale=2.0)
    req = RequestId("agent-1")
    # Prompt contains repeated repository code block
    code_block = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    prompt = [1, 2, 3, *code_block, 99, 100, 10, 20, 30, 40]
    proposer.on_admit(req, prompt)
    prop = proposer.propose(req, max_k=8)
    assert prop.source == "suffix"
    assert prop.confidence >= 4
    assert prop.tokens[:5] == (50, 60, 70, 80, 90)
    proposer.on_commit(req, [50, 60])
    prop2 = proposer.propose(req, max_k=4)
    assert prop2.tokens[:3] == (70, 80, 90)
    proposer.release(req)


@pytest.mark.unit
def test_dspark_gdn_controller_and_sts_calibration() -> None:
    # 1. STS calibration lowers ECE on systematically overconfident drafter probabilities
    cal = SequentialTempCalibrator(max_positions=8, lr=0.1)
    raw = [0.95, 0.90, 0.85, 0.80]
    # Simulate 60% acceptance (overconfident raw probabilities -> high initial ECE)
    probs_before: list[float] = []
    outcomes: list[bool] = []
    for i in range(80):
        acc = 2 if (i % 5) < 3 else 0
        for pos in range(min(acc + 1, len(raw))):
            probs_before.append(raw[pos])
            outcomes.append(pos < acc)
        cal.update(raw, acc)
    ece_before = expected_calibration_error(probs_before, outcomes)
    probs_after = [cal.calibrate(i % 2, p) for i, p in enumerate(probs_before)]
    ece_after = expected_calibration_error(probs_after, outcomes)
    assert ece_after < ece_before

    # 2. DSpark-GDN allocates longer verify windows under PCIe streaming (flat weight cost)
    #    and trims windows at high resident concurrency (above GPU compute ridge).
    resident_model = DSparkGDNCostModel(
        weight_base_ms=14.0, weight_ridge_tokens=24, weight_slope_ms=0.8, c_gdn_per_token_ms=0.15
    )
    spilled_model = DSparkGDNCostModel(
        weight_base_ms=151.5, weight_ridge_tokens=416, weight_slope_ms=0.2, c_gdn_per_token_ms=0.15
    )
    c_res = DSparkGDNController(resident_model)
    c_spill = DSparkGDNController(spilled_model)

    # 4 concurrent requests each with 12 candidate draft probabilities
    probs_4 = [[0.85 * (0.95**j) for j in range(12)] for _ in range(4)]
    plan_res = c_res.allocate_windows(probs_4)
    plan_spill = c_spill.allocate_windows(probs_4)
    assert sum(plan_spill.lengths) > sum(plan_res.lengths)
    assert plan_res.graph_tier >= plan_res.total_rows


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["replay", "closed_form"])
def test_cuda_gdn_verify_factor_and_commit_varlen_and_graph_capture(mode: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not cuda_kernels.is_available():
        pytest.skip("ayaka_cuda_kernels native library not built")

    torch.manual_seed(2026)
    device = torch.device("cuda")
    num_k_heads, num_v_heads, k_dim, v_dim = 4, 8, 64, 64
    scale = k_dim**-0.5

    # Varlen ragged batch of 3 requests: req0=4 (slot 1), req1=6 (slot 2), req2=2 (pad slot 0)
    cu = torch.tensor([0, 4, 10, 12], dtype=torch.int32, device=device)
    slots = torch.tensor([1, 2, 0], dtype=torch.int32, device=device)
    total_rows = 12

    q = torch.randn((total_rows, num_k_heads, k_dim), dtype=torch.float32, device=device)
    k = torch.randn((total_rows, num_k_heads, k_dim), dtype=torch.float32, device=device)
    v = torch.randn((total_rows, num_v_heads, v_dim), dtype=torch.float32, device=device)
    g = -torch.rand((total_rows, num_v_heads), dtype=torch.float32, device=device) * 0.4
    beta = torch.sigmoid(torch.randn((total_rows, num_v_heads), dtype=torch.float32, device=device))

    s_init = torch.randn((4, num_v_heads, k_dim, v_dim), dtype=torch.float32, device=device)
    s_cuda = s_init.clone()

    stash_u = torch.empty((total_rows, num_v_heads, v_dim), dtype=torch.float32, device=device)
    stash_k = torch.empty((total_rows, num_v_heads, k_dim), dtype=torch.float32, device=device)
    stash_g_cum = torch.empty((total_rows, num_v_heads), dtype=torch.float32, device=device)
    stash_g = torch.empty((total_rows, num_v_heads), dtype=torch.float32, device=device)
    out_cuda = torch.empty((total_rows, num_v_heads, v_dim), dtype=torch.float32, device=device)

    gated_delta_verify_factor(
        q,
        k,
        v,
        g,
        beta,
        s_cuda,
        slots,
        cu,
        None,
        stash_u,
        stash_k,
        stash_g_cum,
        stash_g,
        scale=scale,
        use_qk_l2norm=True,
        out=out_cuda,
    )
    # 1. Verify NEVER mutates live ssm_state and zeroes padding slot output
    assert torch.equal(s_cuda, s_init)
    assert torch.equal(out_cuda[10:12], torch.zeros_like(out_cuda[10:12]))

    # 2. Sequential non-speculative reference for req0 (accept 3/4) and req1 (accept 5/6)
    s_ref = s_init.clone()
    out_ref0 = torch.empty((4, num_v_heads, v_dim), dtype=torch.float32, device=device)
    out_ref1 = torch.empty((6, num_v_heads, v_dim), dtype=torch.float32, device=device)
    for t in range(4):
        s_before_t = s_ref[1].clone()
        gated_delta_rule(
            q[t : t + 1],
            k[t : t + 1],
            v[t : t + 1],
            g[t : t + 1],
            beta[t : t + 1],
            s_ref,
            torch.tensor([1], dtype=torch.int32, device=device),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            is_prefill=False,
            scale=scale,
            use_qk_l2norm=True,
            out=out_ref0[t : t + 1],
        )
        if t == 3:
            # Keep s_ref[1] at accepted=3 tokens for commit comparison
            s_ref[1].copy_(s_before_t)

    for t in range(6):
        row = 4 + t
        s_before_t = s_ref[2].clone()
        gated_delta_rule(
            q[row : row + 1],
            k[row : row + 1],
            v[row : row + 1],
            g[row : row + 1],
            beta[row : row + 1],
            s_ref,
            torch.tensor([2], dtype=torch.int32, device=device),
            torch.tensor([0, 1], dtype=torch.int32, device=device),
            is_prefill=False,
            scale=scale,
            use_qk_l2norm=True,
            out=out_ref1[t : t + 1],
        )
        if t == 5:
            s_ref[2].copy_(s_before_t)

    torch.testing.assert_close(out_cuda[0:4], out_ref0, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_cuda[4:10], out_ref1, atol=1e-4, rtol=1e-4)

    # 3. Commit accepted paths [0,1,2] for req0 and [4,5,6,7,8] for req1
    acc_counts = torch.tensor([3, 5, 0], dtype=torch.int32, device=device)
    acc_rows = torch.tensor(
        [
            [0, 1, 2, 0, 0, 0],
            [4, 5, 6, 7, 8, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
        device=device,
    )
    commit_mode = "replay" if mode == "replay" else "closed_form"
    gated_delta_commit_factors(
        s_cuda,
        slots,
        acc_counts,
        acc_rows,
        stash_u,
        stash_k,
        stash_g_cum,
        stash_g,
        mode=commit_mode,
    )
    torch.testing.assert_close(s_cuda[1], s_ref[1], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s_cuda[2], s_ref[2], atol=1e-4, rtol=1e-4)
    assert torch.equal(s_cuda[0], s_init[0])

    # 4. CUDA Graph capture & replay safety for verify kernel
    if mode == "replay":
        out_graph = torch.empty_like(out_cuda)
        s_graph = s_init.clone()
        graph = torch.cuda.CUDAGraph()
        gated_delta_verify_factor(
            q,
            k,
            v,
            g,
            beta,
            s_graph,
            slots,
            cu,
            None,
            stash_u,
            stash_k,
            stash_g_cum,
            stash_g,
            scale=scale,
            use_qk_l2norm=True,
            out=out_graph,
        )
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            gated_delta_verify_factor(
                q,
                k,
                v,
                g,
                beta,
                s_graph,
                slots,
                cu,
                None,
                stash_u,
                stash_k,
                stash_g_cum,
                stash_g,
                scale=scale,
                use_qk_l2norm=True,
                out=out_graph,
            )
        out_graph.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, out_cuda, atol=0.0, rtol=0.0)
