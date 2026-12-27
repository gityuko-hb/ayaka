"""Phase 5 tests: Layer-Grouped Prefill, Multi-Stream MoE, and universal PiecewiseDecoder."""

from __future__ import annotations

from typing import Any

import pytest

from ayaka.configs.model import ModelConfig
from ayaka.core.types import ForwardMode, KVLayoutKind
from ayaka.execution.layer_grouped_prefill import (
    LayerGroup,
    plan_layer_grouped_prefill,
    run_layer_grouped_prefill,
)
from ayaka.utils.dtypes import DType


def _make_prefill_context(
    model: Any,
    pools: list[Any],
    state_pool: Any,
    start: int,
    end: int,
    block_size: int,
    device: Any,
) -> Any:
    import torch

    from ayaka.layers.context import ForwardContext
    from ayaka.ops.linear_attention import LinearAttentionMetadata

    n = end - start
    # Use block 1..(end//block_size + 1) linearly for request 0
    num_blks = (end + block_size - 1) // block_size
    block_ids = torch.arange(1, num_blks + 1, dtype=torch.int32, device=device)
    rows_per_req = torch.tensor([n], dtype=torch.int32, device=device)
    kv_lengths = torch.tensor([end], dtype=torch.int32, device=device)
    meta = model.ops.attention.plan(
        ForwardMode.PREFILL,
        rows_per_req,
        kv_lengths,
        block_ids.unsqueeze(0),
        block_size,
    )
    kv_bufs = {lid: pool.buffers(lid) for pool in pools for lid in pool.group.layer_ids}
    state_bufs = (
        {lid: state_pool.buffers(lid) for lid in state_pool.group.layer_ids}
        if state_pool is not None
        else {}
    )
    lin_meta = (
        LinearAttentionMetadata(
            is_prefill=True,
            cu_seqlens=torch.tensor([0, n], dtype=torch.int32, device=device),
            state_slots=torch.tensor([1], dtype=torch.int32, device=device),
            rows_per_request=rows_per_req,
        )
        if state_pool is not None
        else None
    )
    return ForwardContext(
        attention=meta,
        kv_buffers=kv_bufs,
        state_buffers=state_bufs,
        linear_attention=lin_meta,
    )


@pytest.mark.unit
def test_plan_layer_grouped_prefill_partitions_correctly() -> None:
    # 16 layers, 4 paged full-attention layers (Qwen3.5 3:1), prompt needs 64 blocks/layer,
    # VRAM fits 128 blocks total -> 2 paged layers per group -> 2 groups!
    plan = plan_layer_grouped_prefill(
        16,
        paged_layer_ids=(3, 7, 11, 15),
        prompt_tokens=1024,
        vram_kv_blocks_total=128,
        block_size=16,
    )
    assert plan.needs_grouping is True
    assert plan.num_groups == 2
    assert plan.groups[0] == LayerGroup(0, 0, 11, (3, 7))
    assert plan.groups[1] == LayerGroup(1, 11, 16, (11, 15))

    # When VRAM fits all 4 layers (256 blocks), returns single group with needs_grouping=False
    plan_fit = plan_layer_grouped_prefill(
        16,
        paged_layer_ids=(3, 7, 11, 15),
        prompt_tokens=1024,
        vram_kv_blocks_total=256,
        block_size=16,
    )
    assert plan_fit.needs_grouping is False
    assert plan_fit.num_groups == 1


@pytest.mark.unit
def test_layer_grouped_prefill_matches_standard_chunked_prefill_cpu() -> None:
    torch = pytest.importorskip("torch")
    from ayaka.kvcache.storage.pool import KVPool
    from ayaka.kvcache.storage.spec import KVGroup
    from ayaka.models.llama import LlamaForCausalLM
    from ayaka.ops.backend import load_backend

    torch.manual_seed(7)
    device = torch.device("cpu")
    cfg = ModelConfig(
        architecture="LlamaForCausalLM",
        vocab_size=128,
        hidden_size=64,
        num_layers=6,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=256,
        hidden_act="silu",
        norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    model = LlamaForCausalLM(cfg, ops=ops, dtype=DType.FP32, device=device)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)

    prompt_len = 48
    chunk_size = 16
    block_size = 16
    tokens = torch.randint(0, cfg.vocab_size, (prompt_len,), dtype=torch.long, device=device)
    groups = model.kv_specs(block_size=block_size, layout=KVLayoutKind.NHD)

    # 1. Reference standard chunked prefill (all 6 layers at once)
    pools_ref = [KVPool(g, 16, device=device) for g in groups if isinstance(g, KVGroup)]
    ref_parts: list[Any] = []
    with torch.inference_mode():
        for start in range(0, prompt_len, chunk_size):
            end = min(start + chunk_size, prompt_len)
            ctx = _make_prefill_context(model, pools_ref, None, start, end, block_size, device)
            ref_parts.append(model(tokens[start:end], ctx))
    ref_out = torch.cat(ref_parts, dim=0)

    # 2. Layer-Grouped Prefill (3 groups of 2 layers each)
    plan = plan_layer_grouped_prefill(
        cfg.num_layers,
        paged_layer_ids=tuple(range(cfg.num_layers)),
        prompt_tokens=prompt_len,
        vram_kv_blocks_total=6,  # 3 blocks/layer -> 2 layers per group
        block_size=block_size,
    )
    assert plan.num_groups == 3

    pools_grp = [KVPool(g, 16, device=device) for g in groups if isinstance(g, KVGroup)]
    completed_groups: list[int] = []
    with torch.inference_mode():
        grp_out = run_layer_grouped_prefill(
            model,
            tokens,
            chunk_size=chunk_size,
            plan=plan,
            make_context=lambda _g, s, e: _make_prefill_context(
                model, pools_grp, None, s, e, block_size, device
            ),
            on_group_complete=lambda g: completed_groups.append(g.group_idx),
            stash_on_host=False,
        )

    assert completed_groups == [0, 1, 2]
    max_err = (grp_out - ref_out).abs().max().item()
    assert max_err <= 1e-5, f"Layer-Grouped Prefill mismatch: {max_err}"


@pytest.mark.gpu
def test_layer_grouped_prefill_cuda_async_pinned_and_pageable_fallback() -> None:
    """Verify reusable async pinned stash AND pageable fallback on CUDA match eager prefill."""
    torch = pytest.importorskip("torch")
    from ayaka.kvcache.storage.pool import KVPool
    from ayaka.kvcache.storage.spec import KVGroup
    from ayaka.models.llama import LlamaForCausalLM
    from ayaka.ops.backend import load_backend

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(13)
    device = torch.device("cuda")
    cfg = ModelConfig(
        architecture="LlamaForCausalLM",
        vocab_size=128,
        hidden_size=64,
        num_layers=6,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=256,
        hidden_act="silu",
        norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16)
    model = LlamaForCausalLM(cfg, ops=ops, dtype=DType.BF16, device=device)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.05)

    prompt_len = 48
    chunk_size = 16
    block_size = 16
    tokens = torch.randint(0, cfg.vocab_size, (prompt_len,), dtype=torch.long, device=device)
    groups = model.kv_specs(block_size=block_size, layout=KVLayoutKind.NHD)

    pools_ref = [KVPool(g, 16, device=device) for g in groups if isinstance(g, KVGroup)]
    ref_parts: list[Any] = []
    with torch.inference_mode():
        for start in range(0, prompt_len, chunk_size):
            end = min(start + chunk_size, prompt_len)
            ctx = _make_prefill_context(model, pools_ref, None, start, end, block_size, device)
            ref_parts.append(model(tokens[start:end], ctx))
    ref_out = torch.cat(ref_parts, dim=0)

    plan = plan_layer_grouped_prefill(
        cfg.num_layers,
        paged_layer_ids=tuple(range(cfg.num_layers)),
        prompt_tokens=prompt_len,
        vram_kv_blocks_total=6,
        block_size=block_size,
    )
    for pinned_budget_mb in (64, 0):  # 64 MiB pinned async stream, then 0 MiB pageable fallback
        pools_grp = [KVPool(g, 16, device=device) for g in groups if isinstance(g, KVGroup)]
        with torch.inference_mode():
            grp_out = run_layer_grouped_prefill(
                model,
                tokens,
                chunk_size=chunk_size,
                plan=plan,
                make_context=lambda _g, s, e, p=pools_grp: _make_prefill_context(
                    model, p, None, s, e, block_size, device
                ),
                stash_on_host=True,
                max_pinned_stash_mb=pinned_budget_mb,
            )
            torch.cuda.synchronize(device)
        assert (grp_out.float() - ref_out.float()).abs().max().item() <= 1e-3


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_multistream_moe_parity_eager_cuda_graph_and_paged_pool() -> None:
    torch = pytest.importorskip("torch")
    from ayaka.layers.ffn.dense import GatedMLP
    from ayaka.layers.ffn.moe import MoEBlock
    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.ops.backend import load_backend

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(11)
    device = torch.device("cuda")
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16)
    moe = MoEBlock(
        hidden_size=128,
        intermediate_size=256,
        num_experts=8,
        top_k=2,
        renormalize=True,
        ops=ops,
        dtype=torch.bfloat16,
        device=device,
    )
    shared = GatedMLP(
        128,
        256,
        activation="silu",
        bias=False,
        ops=ops,
        dtype=torch.bfloat16,
        device=device,
    )
    with torch.no_grad():
        for p in (*moe.parameters(), *shared.parameters()):
            p.normal_(0.0, 0.05)

    x = torch.randn(4, 128, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        # Sequential reference (routed without shared_fn + shared separately)
        out_seq = moe(x, shared_fn=None) + shared(x)
        # Multi-stream eager (shared || routed concurrently on aux_stream)
        out_ms = moe(x, shared_fn=shared)
        torch.cuda.synchronize(device)
        assert (out_ms.float() - out_seq.float()).abs().max().item() <= 1e-3

        # Capture Multi-Stream fork/join DAG inside a CUDA Graph and replay!
        x_buf = x.clone()
        out_buf = torch.empty_like(x_buf)

        def body() -> None:
            out_buf.copy_(moe(x_buf, shared_fn=shared))

        side = torch.cuda.Stream(device=device)
        with torch.cuda.stream(side):
            for _ in range(2):
                body()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        torch.cuda.synchronize(device)

        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize(device)
        assert (out_buf.float() - out_seq.float()).abs().max().item() <= 1e-3

        # Multi-Stream MoE on PagedExpertPool (dispatch_exact overlaps shared_fn on aux_stream!)
        pool = PagedExpertPool(
            slots=4,
            num_layers=1,
            num_experts=8,
            hidden_size=128,
            intermediate_size=256,
            dtype=torch.bfloat16,
            device=device,
        )
        moe.experts.gate_up_proj.data = moe.experts.gate_up_proj.data.cpu().pin_memory()
        moe.experts.down_proj.data = moe.experts.down_proj.data.cpu().pin_memory()
        moe.attach_paged_pool(pool, layer_id=0)
        out_paged_ms = moe(x, shared_fn=shared)
        torch.cuda.synchronize(device)
        assert (out_paged_ms.float() - out_seq.float()).abs().max().item() <= 1e-2


@pytest.mark.gpu
def test_piecewise_decoder_supports_qwen3_qwen35_and_guards_paged_moe() -> None:
    torch = pytest.importorskip("torch")
    from ayaka.execution.piecewise_graph import PiecewiseDecoder
    from ayaka.execution.runner import ModelRunner
    from ayaka.kvcache.storage.pool import KVPool, RecurrentStatePool
    from ayaka.kvcache.storage.spec import KVGroup
    from ayaka.kvcache.table import BlockTable
    from ayaka.layers.ffn.moe import MoEBlock
    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.models.qwen3 import Qwen3ForCausalLM
    from ayaka.models.qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
        Qwen3_5MoeForConditionalGeneration,
    )
    from ayaka.ops.backend import load_backend

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(19)
    device = torch.device("cuda")
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16)
    block_size = 16

    # 1. Qwen3ForCausalLM
    q3_cfg = ModelConfig(
        architecture="Qwen3ForCausalLM",
        vocab_size=128,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=256,
        hidden_act="silu",
        norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    q3 = Qwen3ForCausalLM(q3_cfg, ops=ops, dtype=DType.BF16, device=device)
    with torch.no_grad():
        for p in q3.parameters():
            p.normal_(0.0, 0.05)

    tokens = torch.randint(0, 128, (12,), dtype=torch.long, device=device)
    q3_groups = q3.kv_specs(block_size=block_size, layout=KVLayoutKind.NHD)
    q3_pools_ref = [KVPool(g, 8, device=device) for g in q3_groups if isinstance(g, KVGroup)]
    q3_pools_pw = [KVPool(g, 8, device=device) for g in q3_groups if isinstance(g, KVGroup)]
    pw_q3 = PiecewiseDecoder(q3, max_rows=32, device=device)
    with torch.inference_mode():
        ref_q3 = q3(
            tokens, _make_prefill_context(q3, q3_pools_ref, None, 0, 12, block_size, device)
        )
        out_q3 = pw_q3.forward(
            tokens, _make_prefill_context(q3, q3_pools_pw, None, 0, 12, block_size, device)
        )
        torch.cuda.synchronize(device)
    assert pw_q3.replays == 1
    assert (out_q3.float() - ref_q3.float()).abs().max().item() <= 2e-2

    # 2. Hybrid Qwen3_5ForConditionalGeneration (GDN linear + full attention)
    q35_cfg = ModelConfig(
        architecture="Qwen3_5ForConditionalGeneration",
        vocab_size=128,
        hidden_size=64,
        num_layers=4,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=256,
        hidden_act="silu",
        norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
    )
    q35 = Qwen3_5ForConditionalGeneration(q35_cfg, ops=ops, dtype=DType.BF16, device=device)
    with torch.no_grad():
        for p in q35.parameters():
            p.normal_(0.0, 0.05)

    q35_groups = q35.kv_specs(block_size=block_size, layout=KVLayoutKind.NHD)
    q35_state_spec = q35.state_spec()
    assert q35_state_spec is not None
    q35_pools_ref = [KVPool(g, 8, device=device) for g in q35_groups]
    q35_state_ref = RecurrentStatePool(q35_state_spec, 4, device=device)
    q35_pools_pw = [KVPool(g, 8, device=device) for g in q35_groups]
    q35_state_pw = RecurrentStatePool(q35_state_spec, 4, device=device)
    pw_q35 = PiecewiseDecoder(q35, max_rows=32, device=device)
    with torch.inference_mode():
        ref_q35 = q35(
            tokens,
            _make_prefill_context(q35, q35_pools_ref, q35_state_ref, 0, 12, block_size, device),
        )
        out_q35 = pw_q35.forward(
            tokens,
            _make_prefill_context(q35, q35_pools_pw, q35_state_pw, 0, 12, block_size, device),
        )
        torch.cuda.synchronize(device)
    assert pw_q35.replays == 1
    assert (out_q35.float() - ref_q35.float()).abs().max().item() <= 2e-2

    # 3. Guard: ModelRunner MUST disable PiecewiseDecoder when Qwen3_5Moe uses PagedExpertPool
    moe_cfg = ModelConfig(
        architecture="Qwen3_5MoeForConditionalGeneration",
        vocab_size=128,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=4,
        experts_per_token=2,
        max_position_embeddings=256,
        hidden_act="silu",
        norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        layer_types=("linear_attention", "full_attention"),
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
    )
    q35_moe = Qwen3_5MoeForConditionalGeneration(moe_cfg, ops=ops, dtype=DType.BF16, device=device)
    expert_pool = PagedExpertPool(
        slots=2,
        num_layers=2,
        num_experts=4,
        hidden_size=64,
        intermediate_size=64,
        dtype=torch.bfloat16,
        device=device,
    )
    for lid, layer in enumerate(q35_moe.layers):
        mlp = layer.mlp
        assert isinstance(mlp, MoEBlock)
        mlp.attach_paged_pool(expert_pool, layer_id=lid)
    moe_groups = q35_moe.kv_specs(block_size=block_size, layout=KVLayoutKind.NHD)
    moe_pools = [KVPool(g, 8, device=device) for g in moe_groups]
    moe_state_spec = q35_moe.state_spec()
    assert moe_state_spec is not None
    moe_state = RecurrentStatePool(moe_state_spec, 4, device=device)
    table = BlockTable(len(moe_pools), 2, 8)
    runner = ModelRunner(
        q35_moe,
        moe_pools,
        table,
        max_rows=32,
        device=device,
        state_pool=moe_state,
        piecewise_graph=True,
    )
    assert runner.piecewise is None
    runner.release()
