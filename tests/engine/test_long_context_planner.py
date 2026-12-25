"""Tests for the L7 unified long-context memory planner (LC3/LC5) and strict KV admission."""

from __future__ import annotations

from typing import Any

import pytest

from ayaka.configs.model import ModelConfig
from ayaka.core.errors import InvalidRequestError
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import KVLayoutKind, RequestId
from ayaka.engine.long_context_planner import (
    LONG_CONTEXT_MODES,
    estimate_kv_breakdown,
    estimate_model_weights_bytes,
    estimate_recurrent_state_slot_bytes,
    pareto_frontier,
    plan_long_context_configurations,
    select_operating_mode,
)
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.sealkv import SEALKV_BLOCK_SIZE, SealKVPool, SealKVSpec
from ayaka.kvcache.storage.pool import KVPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.scheduler.planning import check_kv_capacity
from ayaka.utils.dtypes import DType

pytestmark = pytest.mark.unit


def _qwen36_config() -> ModelConfig:
    return ModelConfig.from_hf_config(
        {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "tie_word_embeddings": False,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "full_attention_interval": 4,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(40)
                ],
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000.0,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262144,
            },
        }
    )


def _qwen38_config() -> ModelConfig:
    return ModelConfig.from_hf_config(
        {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "tie_word_embeddings": False,
            "text_config": {
                "vocab_size": 248320,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_hidden_layers": 64,
                "full_attention_interval": 4,
                "layer_types": [
                    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(64)
                ],
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000.0,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "max_position_embeddings": 262144,
            },
        }
    )


def test_lc3_kv_breakdown_matches_runtime_pool_allocations_within_5_percent() -> None:
    """Verify LC3 planner KV figures match both geometry math and actual runtime pool tensors."""
    q36 = _qwen36_config()
    q38 = _qwen38_config()
    gib = 1024**3

    bd36_bf16 = estimate_kv_breakdown(q36, 1_000_000, codec="auto")
    bd36_k4v2 = estimate_kv_breakdown(q36, 1_000_000, codec="sealkv_k4v2")
    bd36_k2v2 = estimate_kv_breakdown(q36, 1_000_000, codec="sealkv_k2v2")
    assert bd36_bf16.theoretical_kv_payload_bytes / gib == pytest.approx(19.0735, rel=1e-3)
    assert bd36_k4v2.total_device_kv_bytes / gib == pytest.approx(4.07, rel=0.02)
    assert bd36_k2v2.total_device_kv_bytes / gib == pytest.approx(2.88, rel=0.02)

    bd38_bf16 = estimate_kv_breakdown(q38, 1_000_000, codec="auto")
    bd38_k4v2 = estimate_kv_breakdown(q38, 1_000_000, codec="sealkv_k4v2")
    bd38_k2v2 = estimate_kv_breakdown(q38, 1_000_000, codec="sealkv_k2v2")
    assert bd38_bf16.theoretical_kv_payload_bytes / gib == pytest.approx(61.0352, rel=1e-3)
    assert bd38_k4v2.total_device_kv_bytes / gib == pytest.approx(13.03, rel=0.02)
    assert bd38_k2v2.total_device_kv_bytes / gib == pytest.approx(9.22, rel=0.02)

    assert estimate_recurrent_state_slot_bytes(q36) == int(61.875 * 1024 * 1024)
    assert estimate_recurrent_state_slot_bytes(q38) == int(147.75 * 1024 * 1024)

    pytest.importorskip("torch")
    tiny = ModelConfig(
        architecture="Qwen3_5ForConditionalGeneration",
        vocab_size=64,
        hidden_size=128,
        num_layers=4,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=256,
        max_position_embeddings=2048,
        hidden_act="silu",
        norm_eps=1e-6,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
    )
    est = estimate_kv_breakdown(
        tiny, 1024, compute_dtype=DType.FP16, codec="sealkv_k4v2", chunk_tokens=128
    )
    skv_spec = SealKVSpec(
        num_layers=1, num_kv_heads=2, head_dim=64, dtype=DType.FP16, codec="sealkv_k4v2"
    )
    raw_blks = 8 + 16 + 2 + (128 // SEALKV_BLOCK_SIZE)
    sealed_blks = 1 + (1024 // SEALKV_BLOCK_SIZE)
    pool = SealKVPool(
        skv_spec, num_raw_blocks=raw_blks, num_sealed_blocks=sealed_blks, device="cpu"
    )
    plain_spec = KVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        block_size=16,
        dtype=DType.FP16,
        layout=KVLayoutKind.NHD,
    )
    plain = KVPool(KVGroup((3,), plain_spec), 1 + (128 // 16), device="cpu")
    actual_bytes = pool.nbytes + plain.nbytes + (1024 // 16) * 4
    rel_err = abs(est.total_device_kv_bytes - actual_bytes) / actual_bytes
    assert rel_err < 0.01


def test_lc5_unified_planner_pareto_frontier_and_modes_on_l4() -> None:
    """L4 24 GB unified planner finds feasible 1M MoE plans and rejects infeasible 4 GB plans."""
    q36 = _qwen36_config()
    gib = 1024**3
    l4_candidates = plan_long_context_configurations(
        q36,
        vram_bytes=24 * gib,
        host_ram_bytes=64 * gib,
        target_context=1_000_000,
        non_expert_bits=8.0,
        expert_bits=8.0,
        codecs=("auto", "fp8", "sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2"),
        chunk_sizes=(1024, 2048),
        max_running_options=(1,),
    )
    frontier = pareto_frontier(l4_candidates)
    assert len(frontier) >= 1
    auto_1m = [c for c in l4_candidates if c.kv_codec == "auto"]
    assert all(not c.feasible for c in auto_1m)
    assert all(c.limiting_budget in ("vram", "expert_min_slots") for c in auto_1m)

    for mode in LONG_CONTEXT_MODES:
        chosen = select_operating_mode(l4_candidates, mode)
        assert chosen is not None
        assert chosen.feasible
        assert chosen.yarn_factor == 4.0
        assert chosen.vram_total_bytes <= 24 * gib
        assert chosen.expert_slots > 2000

    small = plan_long_context_configurations(
        q36,
        vram_bytes=4 * gib,
        host_ram_bytes=16 * gib,
        target_context=1_000_000,
        non_expert_bits=8.0,
        expert_bits=8.0,
        codecs=("sealkv_k2v2",),
        chunk_sizes=(512,),
        max_running_options=(1,),
    )
    assert all(not c.feasible and c.limiting_budget != "" for c in small)


def test_admission_control_reserves_prompt_plus_max_tokens() -> None:
    """Strict check_kv_capacity rejects prompt + max_tokens > KV capacity at exact boundary."""
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=16,
        block_size=4,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    kv = KVCacheManager([KVGroup((0,), spec)], [9], max_requests=1, max_blocks_per_request=8)
    assert kv.max_context_tokens == 32

    ok = TokenizedRequest(
        request_id=RequestId("ok"),
        prompt_token_ids=(1,) * 24,
        sampling=SamplingParams(max_tokens=8),
    )
    check_kv_capacity(ok, kv, reserve_output=True)

    over = TokenizedRequest(
        request_id=RequestId("over"),
        prompt_token_ids=(1,) * 24,
        sampling=SamplingParams(max_tokens=9),
    )
    with pytest.raises(InvalidRequestError, match="plus max_tokens"):
        check_kv_capacity(over, kv, reserve_output=True)


def test_pure_attention_dense_model_planner_has_zero_recurrent_state() -> None:
    """Planner works uniformly on pure-Transformer models without GDN layers."""
    llama = ModelConfig(
        architecture="LlamaForCausalLM",
        vocab_size=128256,
        hidden_size=4096,
        num_layers=32,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=14336,
        max_position_embeddings=131072,
        hidden_act="silu",
        norm_eps=1e-5,
        tie_word_embeddings=False,
        rope_theta=500000.0,
    )
    assert estimate_recurrent_state_slot_bytes(llama) == 0
    cands: list[Any] = plan_long_context_configurations(
        llama,
        vram_bytes=24 * 1024**3,
        host_ram_bytes=64 * 1024**3,
        target_context=131_072,
        non_expert_bits=4.0,
        codecs=("auto", "fp8", "sealkv_k4v2"),
        chunk_sizes=(2048,),
        max_running_options=(1,),
    )
    assert any(c.feasible and c.vram_state_bytes == 0 for c in cands)


def test_embedding_and_head_stay_16_bit_and_the_embedding_can_leave_the_device() -> None:
    cfg = _qwen36_config()
    table = cfg.vocab_size * cfg.hidden_size * 2
    fp8, _, _ = estimate_model_weights_bytes(cfg, non_expert_bits=8.0, expert_bits=8.0)
    int4, _, _ = estimate_model_weights_bytes(cfg, non_expert_bits=4.0, expert_bits=4.0)
    assert int4 > 2 * table
    assert fp8 - 2 * table == pytest.approx(2 * (int4 - 2 * table), rel=1e-6)
    on_host, _, _ = estimate_model_weights_bytes(
        cfg, non_expert_bits=8.0, expert_bits=8.0, embed_on_host=True
    )
    assert fp8 - on_host == table

    def slots(*, embed_on_host: bool) -> int:
        [plan] = plan_long_context_configurations(
            cfg,
            vram_bytes=22 * 1024**3,
            host_ram_bytes=64 * 1024**3,
            target_context=131_072,
            non_expert_bits=8.0,
            codecs=("auto",),
            chunk_sizes=(2048,),
            max_running_options=(1,),
            embed_on_host=embed_on_host,
        )
        return plan.expert_slots

    assert slots(embed_on_host=True) > slots(embed_on_host=False)
