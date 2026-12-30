"""End-to-end plan_engine, build_engine, and LLM.generate wiring tests for SealKV Tiered and DCA."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import ConfigError
from ayaka.core.params import SamplingParams
from ayaka.engine.build import build_engine, plan_engine
from ayaka.engine.llm import LLM
from ayaka.entrypoints.cli._plan import plan_lines, plan_report
from ayaka.utils.dtypes import DType

torch = pytest.importorskip("torch")

from llama_support import llama_config, llama_state, write_llama  # noqa: E402
from tiny_model import tiny_tokenizer  # noqa: E402
from tokenizer_fakes import MODEL_VOCAB  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        if os.environ.get("AYAKA_REQUIRE_GPU"):
            pytest.fail("AYAKA_REQUIRE_GPU is set but CUDA is unavailable")
        pytest.skip("CUDA GPU required")


def _write_tiny_sealkv_llama(directory: Path, *, with_dca: bool = False) -> Path:
    cfg = llama_config(
        vocab_size=MODEL_VOCAB,
        hidden_size=256,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=128,
        max_position_embeddings=1024,
    )
    state = llama_state(cfg, seed=7)
    write_llama(directory, state, cfg)
    if with_dca:
        cfg_path = directory / "config.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw["dual_chunk_attention_config"] = {
            "chunk_size": 384,
            "local_size": 128,
            "original_max_position_embeddings": 384,
        }
        cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return directory


@pytest.mark.unit
def test_cpu_dca_engine_runs_past_chunk_len_and_rejects_cpu_sealkv(tmp_path: Path) -> None:
    ckpt = _write_tiny_sealkv_llama(tmp_path / "llama-dca-cpu", with_dca=True)

    # SealKV tiered on CPU fails cleanly via resolve_kv_codec (requires CUDA fp16/bf16)
    bad_cfg = EngineConfig(
        source=ModelSourceConfig(str(ckpt)),
        device=DeviceConfig(device="cpu", dtype=DType.FP32, cuda_graph=False),
        cache=CacheConfig(block_size=16, kv_dtype="sealkv_k4v2", sealkv_tiered=True),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=128),
    )
    with pytest.raises(ConfigError, match="SEALKV_UNSUPPORTED"):
        plan_engine(bad_cfg)

    # Standard CPU engine with Dual Chunk Attention crosses chunk_len=256 cleanly
    dca_cfg = EngineConfig(
        source=ModelSourceConfig(str(ckpt)),
        device=DeviceConfig(device="cpu", dtype=DType.FP32, cuda_graph=False),
        cache=CacheConfig(block_size=16, kv_dtype="auto"),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=128),
    )
    plan = plan_engine(dca_cfg)
    assert plan.model_config.dual_chunk_attention is not None
    assert plan.model_config.dual_chunk_attention.chunk_len == 256

    core = build_engine(dca_cfg, tokenizer=tiny_tokenizer())
    try:
        prompt = "Dual Chunk Attention test sequence. " * 10  # 360 bytes > chunk_len=256
        with LLM(core) as llm:
            out = llm.generate(prompt, SamplingParams(max_tokens=3, temperature=0.0))
            assert not isinstance(out, list)
            assert len(out.outputs[0].token_ids) == 3
    finally:
        core.shutdown()


@pytest.mark.gpu
def test_gpu_plan_engine_and_cli_report_include_sealkv_tiereds(tmp_path: Path) -> None:
    _require_cuda()
    ckpt = _write_tiny_sealkv_llama(tmp_path / "llama-tiered-gpu", with_dca=True)
    cfg = EngineConfig(
        source=ModelSourceConfig(str(ckpt)),
        device=DeviceConfig(device="cuda", dtype=DType.BF16, cuda_graph=False),
        cache=CacheConfig(
            block_size=16,
            kv_dtype="sealkv_k4v2",
            sealkv_tiered=True,
            sealkv_group_budget=4,
            sealkv_read_mode="guard",
            sealkv_guard_policy="calibrated",
            sealkv_guard_eps=0.05,
            sealkv_index_layout="guard_box4",
        ),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=128),
    )

    plan = plan_engine(cfg)
    assert plan.sealkv_tiered is True
    assert plan.sealkv_tiered_index_bytes > 0
    assert plan.host_cold_kv_bytes > 0
    assert plan.model_config.dual_chunk_attention is not None
    assert plan.model_config.dual_chunk_attention.chunk_len == 256

    report = plan_report(plan, str(ckpt))
    mem = report["memory"]
    assert isinstance(mem, dict)
    assert mem["sealkv_tiered"] is True
    assert mem["host_cold_kv_bytes"] == plan.host_cold_kv_bytes

    text = "\n".join(plan_lines(plan, str(ckpt)))
    assert "cold RAM" in text
    assert "SealKV Tiered host slab store" in text


@pytest.mark.gpu
def test_auto_concurrency_reserves_matching_host_and_gpu_capacity(tmp_path: Path) -> None:
    from dataclasses import replace

    from ayaka.kvcache.sealkv_tiered_memory import sealkv_tiered_group_count

    _require_cuda()
    ckpt = _write_tiny_sealkv_llama(tmp_path / "llama-auto", with_dca=True)
    cfg = EngineConfig(
        source=ModelSourceConfig(str(ckpt)),
        device=DeviceConfig(device="cuda", dtype=DType.BF16),
        cache=CacheConfig(
            block_size=16,
            kv_dtype="sealkv_k4v2",
            sealkv_tiered=True,
            sealkv_group_budget=4,
            num_blocks=65,
        ),
        scheduler=SchedulerConfig(max_tokens_per_step=128),
    )
    plan = plan_engine(cfg)
    assert plan.max_running == 2
    auto = plan_engine(replace(cfg, cache=replace(cfg.cache, num_blocks=None)))
    assert 1 <= auto.max_running <= 128
    assert auto.sealkv_tiered_total_groups == auto.max_running * sealkv_tiered_group_count(1024)
    assert auto.sealkv_tiered_scratch_blocks <= auto.budget.kv_blocks[0]
    assert plan.sealkv_tiered_total_groups == plan.max_running * sealkv_tiered_group_count(1024)
    assert plan.kv_blocks == 1 + plan.max_running * 64
    assert plan.sealkv_tiered_scratch_blocks <= 65
    fixed = plan_engine(
        replace(cfg, scheduler=replace(cfg.scheduler, max_running=plan.max_running))
    )
    assert fixed.host_cold_kv_bytes == plan.host_cold_kv_bytes
    assert fixed.sealkv_fixed_bytes == plan.sealkv_fixed_bytes
    with pytest.raises(ConfigError, match="eager"):
        plan_engine(replace(cfg, device=replace(cfg.device, cuda_graph=True)))
    cfg_path = ckpt / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw["dual_chunk_attention_config"] = {"chunk_size": 128, "local_size": 32}
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="multiple of 128"):
        plan_engine(cfg)


@pytest.mark.gpu
def test_gpu_build_engine_and_llm_generate_end_to_end_sealkv_tiered_with_dca(
    tmp_path: Path,
) -> None:
    _require_cuda()
    ckpt = _write_tiny_sealkv_llama(tmp_path / "llama-tiered-dca-gpu", with_dca=True)
    cfg = EngineConfig(
        source=ModelSourceConfig(str(ckpt)),
        device=DeviceConfig(device="cuda", dtype=DType.BF16),
        cache=CacheConfig(
            block_size=16,
            num_blocks=33,
            kv_dtype="sealkv_k4v2",
            sealkv_tiered=True,
            sealkv_group_budget=4,
            sealkv_read_mode="guard",
            sealkv_guard_policy="calibrated",
            sealkv_guard_eps=0.05,
            sealkv_index_layout="guard_box4",
        ),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=128),
    )

    core = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        sealkv_mgr = core.kv.sealkv_manager
        assert sealkv_mgr is not None
        assert sealkv_mgr.tiered_active is True

        # The 33-block physical GPU allowance is smaller than the 720-token
        # prompt. Admission follows the logical length backed by host groups.
        assert core.kv.max_context_tokens == 1024
        prompt = "The quick brown fox jumps over the lazy dog. " * 16  # 720 bytes
        with LLM(core) as llm:
            out = llm.generate(prompt, SamplingParams(max_tokens=4, temperature=0.0))
            assert not isinstance(out, list)
            assert len(out.outputs) == 1
            assert len(out.outputs[0].token_ids) == 4
            stats = sealkv_mgr.tiered_stats()
            assert stats.active is True
            assert stats.groups_published_total >= 2
            assert stats.groups_read_total >= 2
            assert stats.d2h_bytes_total > 0
            assert stats.h2d_bytes_total > 0
            # Request completed -> all cold groups retired cleanly (zero leaks!)
            assert stats.groups_live == 0
            assert stats.groups_retired_total == stats.groups_published_total
    finally:
        core.shutdown()
