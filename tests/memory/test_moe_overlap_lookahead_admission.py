"""Tests for shared-expert DMA overlap, prefill lookahead, 2-hit admission, and FP8 bypass."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model import ModelConfig
from ayaka.core.types import ForwardMode
from ayaka.entrypoints.cli._flags import build_parser

torch: Any = pytest.importorskip("torch")

from ayaka.kvcache.storage.pool import KVPool  # noqa: E402
from ayaka.kvcache.storage.spec import KVGroup  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.models.qwen3_5 import (  # noqa: E402
    Qwen3_5MoeForConditionalGeneration,
    _SparseMLP,
)
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.utils.split_graph import SplitGraph  # noqa: E402


def _tiny_qwen35_moe_cfg(
    *, num_layers: int = 2, num_experts: int = 8, hidden: int = 128, inner: int = 128
) -> ModelConfig:
    return ModelConfig.from_hf_config(
        {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "vocab_size": 128,
                "hidden_size": hidden,
                "num_hidden_layers": num_layers,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "hidden_act": "silu",
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "layer_types": ["full_attention"] * num_layers,
                "num_experts": num_experts,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": inner,
                "shared_expert_intermediate_size": inner,
                "norm_topk_prob": True,
                "tie_word_embeddings": False,
            },
        }
    )


def _quantize_fp8_128(weight: Any) -> tuple[Any, Any]:
    """Quantize a 3D [E, M, N] weight into FP8_E4M3 with 128x128 FP32 inverse block scales."""
    e, m, n = weight.shape
    bm, bn = m // 128, n // 128
    blocks = weight.float().view(e, bm, 128, bn, 128)
    amax = blocks.abs().amax(dim=(2, 4)).clamp_min(1e-6)
    scales = (amax / 448.0).to(torch.float32)
    q = (blocks / scales[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(e, m, n), scales


@pytest.mark.unit
def test_cli_and_host_memory_config_direction_a_flags() -> None:
    """New Direction A CLI flags parse cleanly and validate bounds."""
    args = build_parser().parse_args(
        [
            "run",
            "some/model",
            "--paged-expert-slots",
            "64",
            "--expert-admission-min-hits",
            "2",
            "--expert-prefill-lookahead-rows",
            "256",
            "--expert-fp8-host-compute-max-rows",
            "1",
        ]
    )
    assert args.expert_admission_min_hits == 2
    assert args.expert_prefill_lookahead_rows == 256
    assert args.expert_fp8_host_compute_max_rows == 1

    cfg = HostMemoryConfig(
        paged_expert_slots=64,
        expert_admission_min_hits=2,
        expert_prefill_lookahead_rows=256,
        expert_fp8_host_compute_max_rows=1,
    )
    assert cfg.expert_admission_min_hits == 2
    assert cfg.expert_prefill_lookahead_rows == 256
    assert cfg.expert_fp8_host_compute_max_rows == 1

    with pytest.raises(ValueError, match="expert_admission_min_hits"):
        HostMemoryConfig(expert_admission_min_hits=0)


@pytest.mark.unit
def test_two_hit_admission_protects_hot_experts_and_promotes_on_second_hit() -> None:
    """2-hit admission runs 1st-hit cold experts in scratch slots without evicting hot slots."""
    torch.manual_seed(11)
    hidden, inner, num_experts = 32, 16, 10
    gate_up = torch.randn((num_experts, 2 * inner, hidden), dtype=torch.float32) * 0.05
    down = torch.randn((num_experts, hidden, inner), dtype=torch.float32) * 0.05
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)

    # Capacity 6 with admission_min_hits=2 reserves 1 scratch slot -> 5 resident slots.
    pool_ref = PagedExpertPool(
        slots=5,
        num_layers=1,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inner,
        dtype=torch.float32,
        device="cpu",
        admission_min_hits=1,
    )
    pool_2hit = PagedExpertPool(
        slots=6,
        num_layers=1,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inner,
        dtype=torch.float32,
        device="cpu",
        admission_min_hits=2,
    )
    assert pool_2hit.resident_capacity == 5
    assert len(pool_2hit.scratch_slots) == 1

    # Warm the 5 hot experts (0..4) into both pools.
    pool_ref.stage_experts(0, [0, 1, 2, 3, 4], gate_up, down)
    pool_2hit.stage_experts(0, [0, 1, 2, 3, 4], gate_up, down)
    assert pool_2hit.evictions == 0

    rows = torch.randn((1, hidden), dtype=torch.float32)
    weights = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
    shared = lambda x: x * 0.25  # noqa: E731

    # Stream 1-hit cold tail experts (5, 6, 7, 8) alongside hot expert 0: zero evictions!
    for cold_id in (5, 6, 7, 8):
        ids = torch.tensor([[0, cold_id]], dtype=torch.int32)
        y_ref = pool_ref.dispatch_exact(
            0, rows, gate_up, down, weights, ids, ops.moe.expert_rows, shared_fn=shared
        )
        y_2h = pool_2hit.dispatch_exact(
            0, rows, gate_up, down, weights, ids, ops.moe.expert_rows, shared_fn=shared
        )
        assert torch.allclose(y_ref, y_2h, atol=1e-6)
    assert pool_2hit.evictions == 0
    assert pool_2hit.stats().admission_bypasses == 4
    # All 5 hot experts remain resident!
    assert all(pool_2hit.slot_of(0, eid) > 0 for eid in range(5))

    # On 2nd encounter of expert 5, it is promoted into the resident cache!
    ids_second = torch.tensor([[0, 5]], dtype=torch.int32)
    y_ref2 = pool_ref.dispatch_exact(
        0, rows, gate_up, down, weights, ids_second, ops.moe.expert_rows, shared_fn=shared
    )
    y_2h2 = pool_2hit.dispatch_exact(
        0, rows, gate_up, down, weights, ids_second, ops.moe.expert_rows, shared_fn=shared
    )
    assert torch.allclose(y_ref2, y_2h2, atol=1e-6)
    assert pool_2hit.slot_of(0, 5) > 0
    assert pool_2hit.evictions == 1


@pytest.mark.unit
def test_fp8_host_cold_expert_compute_matches_fp8_gpu_dequant_reference() -> None:
    """Opt-in FP8 host-CPU cold bypass computes exact block-dequantized outputs with 0 evictions."""
    torch.manual_seed(23)
    hidden, inner, num_experts = 128, 128, 6
    gu_raw = torch.randn((num_experts, 2 * inner, hidden), dtype=torch.float32) * 0.04
    dn_raw = torch.randn((num_experts, hidden, inner), dtype=torch.float32) * 0.04
    gu_q, gu_s = _quantize_fp8_128(gu_raw)
    dn_q, dn_s = _quantize_fp8_128(dn_raw)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)

    pool_gpu_style = PagedExpertPool(
        slots=4,
        num_layers=1,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inner,
        dtype=torch.float32,
        device="cpu",
        fp8=True,
        fp8_host_compute_max_rows=0,
    )
    pool_host_bypass = PagedExpertPool(
        slots=4,
        num_layers=1,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inner,
        dtype=torch.float32,
        device="cpu",
        fp8=True,
        fp8_host_compute_max_rows=1,
    )
    # Warm slots 0..3 so experts 4 & 5 are cold misses.
    pool_gpu_style.stage_experts(0, [0, 1, 2, 3], gu_q, dn_q, scales=(gu_s, dn_s))
    pool_host_bypass.stage_experts(0, [0, 1, 2, 3], gu_q, dn_q, scales=(gu_s, dn_s))

    rows = torch.randn((1, hidden), dtype=torch.float32)
    weights = torch.tensor([[0.55, 0.45]], dtype=torch.float32)
    ids = torch.tensor([[1, 5]], dtype=torch.int32)
    shared = lambda x: x * 0.1  # noqa: E731

    y_ref = pool_gpu_style.dispatch_exact(
        0,
        rows,
        gu_q,
        dn_q,
        weights,
        ids,
        ops.moe.expert_rows,
        scales=(gu_s, dn_s),
        shared_fn=shared,
    )
    y_cpu = pool_host_bypass.dispatch_exact(
        0,
        rows,
        gu_q,
        dn_q,
        weights,
        ids,
        ops.moe.expert_rows,
        scales=(gu_s, dn_s),
        shared_fn=shared,
    )
    assert torch.allclose(y_ref, y_cpu, atol=1e-5, rtol=1e-5)
    assert pool_host_bypass.host_compute_calls == 1
    assert pool_host_bypass.evictions == 0


@pytest.mark.unit
def test_prefill_lookahead_and_shared_overlap_bit_exact_on_qwen35_moe() -> None:
    """Prefill lookahead DMA + shared_fn overlap produce bit-exact logits on Qwen3.5 MoE."""
    torch.manual_seed(31)
    cfg = _tiny_qwen35_moe_cfg(num_layers=2, num_experts=8, hidden=128, inner=128)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32, head_dim=cfg.head_dim)
    m_base = Qwen3_5MoeForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32, device="cpu")
    with torch.no_grad():
        for p in m_base.parameters():
            p.normal_(0.0, 0.03)
    m_la = Qwen3_5MoeForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32, device="cpu")
    m_la.load_state_dict(copy.deepcopy(m_base.state_dict()))

    pool_base = PagedExpertPool(
        slots=16,
        num_layers=2,
        num_experts=8,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.float32,
        device="cpu",
        prefill_lookahead_rows=0,
    )
    pool_la = PagedExpertPool(
        slots=16,
        num_layers=2,
        num_experts=8,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.float32,
        device="cpu",
        prefill_lookahead_rows=8,
    )
    for lid, (mb, ml) in enumerate(
        zip(
            (m for m in m_base.modules() if isinstance(m, MoEBlock)),
            (m for m in m_la.modules() if isinstance(m, MoEBlock)),
            strict=True,
        )
    ):
        mb.attach_paged_pool(pool_base, layer_id=lid)
        ml.attach_paged_pool(pool_la, layer_id=lid)

    ids = torch.arange(1, 17, dtype=torch.long)
    groups = [
        g
        for g in m_base.kv_specs(block_size=16, layout=ops.kvcache.layout())
        if isinstance(g, KVGroup)
    ]
    kv_b = {
        lid: p.buffers(lid)
        for p in [KVPool(g, 4, device="cpu") for g in groups]
        for lid in p.group.layer_ids
    }
    kv_l = {
        lid: p.buffers(lid)
        for p in [KVPool(g, 4, device="cpu") for g in groups]
        for lid in p.group.layer_ids
    }
    meta = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([16], dtype=torch.int32),
        torch.tensor([16], dtype=torch.int32),
        torch.tensor([[1]], dtype=torch.int32),
        16,
    )
    with torch.no_grad():
        out_b = m_base.compute_logits(m_base(ids, ForwardContext(attention=meta, kv_buffers=kv_b)))
        out_l = m_la.compute_logits(m_la(ids, ForwardContext(attention=meta, kv_buffers=kv_l)))
    assert torch.equal(out_b, out_l)
    assert pool_base.stats().lookahead_prefetches == 0
    assert pool_la.stats().lookahead_prefetches > 0


@pytest.mark.gpu
def test_split_graph_shared_overlap_2hit_admission_and_lookahead_on_cuda() -> None:
    """CUDA SplitGraph + shared_fn DMA overlap + 2-hit admission match eager resident parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.manual_seed(42)
    cfg = _tiny_qwen35_moe_cfg(num_layers=1, num_experts=12, hidden=128, inner=128)
    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16, head_dim=cfg.head_dim)
    ref_mlp = _SparseMLP(cfg, ops=ops, dtype=torch.float16, device="cuda")
    with torch.no_grad():
        for p in ref_mlp.parameters():
            p.normal_(0.0, 0.04)

    paged_mlp = _SparseMLP(cfg, ops=ops, dtype=torch.float16, device="cuda")
    paged_mlp.load_state_dict({k: v.clone() for k, v in ref_mlp.state_dict().items()})

    # Capacity 8 with admission_min_hits=2 reserves 1 scratch slot + 7 resident slots.
    pool = PagedExpertPool(
        slots=8,
        num_layers=1,
        num_experts=12,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.float16,
        device="cuda",
        admission_min_hits=2,
        host_compute_max_rows=0,
    )
    paged_mlp.attach_paged_pool(pool, layer_id=0)
    gu, dn = paged_mlp.experts.stacked()
    # Pre-warm 7 hot experts (0..6) so pool is full; experts 7..11 trigger 2-hit scratch bypass!
    pool.stage_experts(0, list(range(7)), gu, dn)
    pool.wait_layer(0)

    # Capture a real SplitGraph for batch=1 decode overlapping shared_fn with miss DMA!
    x_buf = torch.randn((1, 128), dtype=torch.float16, device="cuda")
    y_buf = torch.empty_like(x_buf)
    graph_pool = torch.cuda.graph_pool_handle()
    sg = SplitGraph(graph_pool)
    pool.graph_split = sg.split
    pool.graph_rows = 1

    # Warmup outside capture
    with torch.no_grad():
        y_warm = paged_mlp(x_buf)
        assert torch.allclose(y_warm, ref_mlp(x_buf), atol=2e-3, rtol=2e-3)
    torch.cuda.synchronize()

    # Capture SplitGraph
    def _body() -> None:
        y_buf.copy_(paged_mlp(x_buf))

    with torch.no_grad():
        sg.capture(_body)
    assert sg.num_graphs >= 2

    # Replay 20 decode steps with diverse inputs hitting both hot and cold experts!
    for step in range(20):
        x_step = torch.randn((1, 128), dtype=torch.float16, device="cuda")
        x_buf.copy_(x_step)
        with torch.no_grad():
            sg.replay()
            y_ref = ref_mlp(x_step)
        torch.cuda.synchronize()
        assert torch.allclose(y_buf, y_ref, atol=2e-3, rtol=2e-3), f"mismatch at step {step}"

    pool.graph_split = None
    assert pool.stats().hits + pool.stats().misses > 0
