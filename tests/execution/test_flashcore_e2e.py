"""Phase 4 end-to-end tests for FlashCore v2: LookaheadSchedule, hooks, and CUDA Graph paging."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model import ModelConfig
from ayaka.core.types import KVLayoutKind
from ayaka.kvcache.flashcore import FlashCorePager, LookaheadSchedule
from ayaka.kvcache.sealkv import SEALKV_K4V2_CODEC, SealKVPool, SealKVSpec
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from pathlib import Path


def _base_model_cfg(**overrides: object) -> ModelConfig:
    defaults: dict[str, object] = {
        "architecture": "LlamaForCausalLM",
        "vocab_size": 1024,
        "hidden_size": 256,
        "num_layers": 16,
        "num_attention_heads": 8,
        "num_kv_heads": 2,
        "head_dim": 64,
        "intermediate_size": 512,
        "max_position_embeddings": 8192,
        "hidden_act": "silu",
        "norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "rope_theta": 500000.0,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


@pytest.mark.unit
def test_lookahead_schedule_all_four_model_families() -> None:
    # 1. Hybrid 3:1 GDN (Qwen3.5/3.6/4)
    qwen35_types = tuple(
        "full_attention" if (i % 4 == 3) else "linear_attention" for i in range(16)
    )
    sched_gdn = LookaheadSchedule.from_model_config(
        _base_model_cfg(
            architecture="Qwen3_5ForCausalLM",
            layer_types=qwen35_types,
            head_dim=256,
        )
    )
    assert sched_gdn.family == "hybrid_gdn"
    assert sched_gdn.paged_layers == (3, 7, 11, 15)
    assert sched_gdn.lookahead == 3
    assert sched_gdn.num_banks == 2
    assert dict(sched_gdn.trigger_to_target) == {0: 3, 4: 7, 8: 11, 12: 15}

    # 2. Alternating Sliding Window (Gemma4 / GPT-OSS)
    gemma4_types = tuple(
        "full_attention" if (i % 4 == 3) else "sliding_attention" for i in range(12)
    )
    sched_win = LookaheadSchedule.from_model_config(
        _base_model_cfg(
            architecture="Gemma4ForCausalLM",
            num_layers=12,
            layer_types=gemma4_types,
            sliding_window=1024,
        )
    )
    assert sched_win.family == "alternating_window"
    assert sched_win.paged_layers == (3, 7, 11)
    assert sched_win.lookahead == 3
    assert sched_win.num_banks == 2

    # 3. Dense GQA (Llama / Qwen2 / Qwen3)
    sched_dense = LookaheadSchedule.from_model_config(_base_model_cfg(num_layers=16))
    assert sched_dense.family == "dense_gqa"
    assert sched_dense.lookahead == 2
    assert sched_dense.num_banks == 3
    assert sched_dense.paged_layers == tuple(range(2, 16))
    assert sched_dense.trigger_to_target[0] == 2
    assert sched_dense.trigger_to_target[13] == 15

    # 4. DeepSeek MLA
    sched_mla = LookaheadSchedule.from_model_config(
        _base_model_cfg(
            architecture="DeepseekV3ForCausalLM",
            num_layers=12,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
    )
    assert sched_mla.family == "mla"
    assert sched_mla.lookahead == 2
    assert sched_mla.num_banks == 3
    assert sched_mla.paged_layers == tuple(range(2, 12))


@pytest.mark.unit
def test_host_memory_flashcore_config_defaults_and_validation() -> None:
    cfg = HostMemoryConfig()
    assert cfg.flashcore_arena is False
    assert cfg.flashcore_lookahead == 0
    assert cfg.flashcore_top_k_blocks == 128
    assert cfg.flashcore_verify_crc is False
    assert cfg.flashcore_index_per_kv_head is None

    cfg2 = HostMemoryConfig(
        disk_kv_dir="flashcore_test_dir",
        flashcore_arena=True,
        flashcore_lookahead=3,
        flashcore_top_k_blocks=64,
        flashcore_verify_crc=True,
        flashcore_index_per_kv_head=True,
    )
    assert cfg2.flashcore_arena is True
    assert cfg2.flashcore_lookahead == 3

    with pytest.raises(ValueError, match="flashcore_top_k_blocks"):
        HostMemoryConfig(flashcore_top_k_blocks=0)
    with pytest.raises(TypeError):
        HostMemoryConfig(flashcore_arena="yes")  # type: ignore[arg-type]


@pytest.mark.gpu
def test_flashcore_pager_cuda_graph_e2e_parity_and_pi_controller(tmp_path: Path) -> None:
    import torch

    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA + native kernels required")

    torch.manual_seed(42)
    device = torch.device("cuda")
    num_layers = 2
    num_heads = 16
    num_kv_heads = 2
    head_dim = 256
    block_size = 16
    sink_blocks = 2
    window_blocks = 2
    num_sealed = 16  # 256 sealed tokens + 32 sink + 32 window = 320 tokens
    total_blocks = sink_blocks + num_sealed + window_blocks
    kv_len = total_blocks * block_size
    scale = 1.0 / math.sqrt(head_dim)

    spec = SealKVSpec(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=sink_blocks,
        window_blocks=window_blocks,
    )
    pool = SealKVPool(
        spec,
        num_raw_blocks=sink_blocks + num_sealed + window_blocks + 4,
        num_sealed_blocks=num_sealed + 4,
        device=device,
    )

    qwen35_cfg = _base_model_cfg(
        architecture="Qwen3_5ForCausalLM",
        num_layers=8,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layer_types=tuple(
            "full_attention" if i in (3, 7) else "linear_attention" for i in range(8)
        ),
    )
    schedule = LookaheadSchedule.from_model_config(qwen35_cfg)
    assert schedule.paged_layers == (3, 7)

    pager = FlashCorePager(
        pool,
        schedule=schedule,
        arena_path=tmp_path / "flashcore_e2e.arena",
        arena_bytes=8 * 1024 * 1024,
        max_batch=2,
        max_blocks=64,
        top_k_blocks=num_sealed,  # select all sealed blocks so we verify exact parity!
        slots_per_bank=32,
        index_per_kv_head=True,
        rope_dim=0,
    )
    try:
        # Populate raw blocks for all tokens and seal the middle blocks across both layers
        raw_ids = list(range(1, total_blocks + 1))
        for li in range(num_layers):
            buf = pool.buffers(li)
            buf.raw_k[1 : total_blocks + 1].copy_(
                torch.randn(
                    total_blocks,
                    block_size,
                    num_kv_heads,
                    head_dim,
                    device=device,
                    dtype=torch.bfloat16,
                )
                * 0.25
            )
            buf.raw_v[1 : total_blocks + 1].copy_(
                torch.randn(
                    total_blocks,
                    block_size,
                    num_kv_heads,
                    head_dim,
                    device=device,
                    dtype=torch.bfloat16,
                )
                * 0.25
            )

        src_raw_mid = torch.tensor(
            raw_ids[sink_blocks : sink_blocks + num_sealed], dtype=torch.int32, device=device
        )
        dst_sealed = torch.arange(1, num_sealed + 1, dtype=torch.int32, device=device)
        pool.seal_blocks_all_layers(src_raw_mid, dst_sealed)

        # Spill half of the sealed blocks (odd sealed IDs 1, 3, 5, ..., 15) to NVMe Arena
        spilled_ids = [sid for sid in range(1, num_sealed + 1) if sid % 2 == 1]
        for li in range(num_layers):
            for sid in spilled_ids:
                off = pager.spill_sealed_block(li, sid)
                assert off >= 0
        assert pager.drain_spills(timeout_ms=5000)

        # Verify HW CRC32C tail integrity footer on spilled blocks
        assert pager.verify_spilled_block(0, spilled_ids[0]) is True
        # Verify BLAKE2b dedup skips duplicate spill
        before_dedup = pager.stats().dedup_skipped_spills
        pager.spill_sealed_block(0, spilled_ids[0])
        assert pager.stats().dedup_skipped_spills == before_dedup + 1

        # Calibrate hardware R_target
        targets = pager.calibrate_targets()
        assert len(targets) == num_layers
        assert all(t >= 1.0 for t in targets)

        # Build full_table (all sealed blocks resident in HBM — exact reference oracle)
        # vs hbm_table (spilled odd blocks evicted = 0 in HBM, only present via index_table + NVMe!)
        full_row = (
            raw_ids[:sink_blocks]
            + [-sid for sid in range(1, num_sealed + 1)]
            + raw_ids[sink_blocks + num_sealed :]
        )
        hbm_row = [0 if (entry < 0 and (-entry) in spilled_ids) else entry for entry in full_row]
        index_table = torch.tensor([full_row], dtype=torch.int32, device=device)
        hbm_table = torch.tensor([hbm_row], dtype=torch.int32, device=device)
        kv_lengths = torch.tensor([kv_len], dtype=torch.int32, device=device)

        q = torch.randn(1, num_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5
        out_ref = torch.empty_like(q)
        pool.decode_attend(0, q, index_table, kv_lengths, out_ref, scale=scale)

        out_fc = torch.empty_like(q)
        # Warm up + capture BOTH emit_lookahead (L-d) and attend_layer (L) inside ONE CUDA Graph!
        pager.wake()
        pager.d_alpha.fill_(0.20)
        pager.d_gamma.fill_(0.50)

        def step_body() -> None:
            pager.emit_lookahead(0, q, index_table, hbm_table, kv_lengths, top_k=num_sealed)
            pager.attend_layer(
                0, q, hbm_table, kv_lengths, out_fc, scale=scale, q_pre_rope=q, top_k=num_sealed
            )

        # Warmup on side stream
        side = torch.cuda.Stream(device=device)
        with torch.cuda.stream(side):
            for _ in range(2):
                step_body()
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_body()
        torch.cuda.synchronize(device)

        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize(device)

        max_err = (out_fc.float() - out_ref.float()).abs().max().item()
        assert max_err <= 2e-3, f"FlashCore CUDA Graph Hot+Cold merge parity failed: {max_err}"

        st = pager.stats()
        assert st.daemon_stats.total_errors == 0
        assert st.daemon_stats.total_requests >= 22  # 2 warmup + 1 capture + 20 replays
        assert st.daemon_stats.total_pages_read >= 20 * len(spilled_ids)
        assert st.daemon_stats.total_sqes_issued > 0
        # PI controller drove alpha down from 0.20 -> 0.0 because actual misses (8) < R_target (32)
        assert math.isfinite(st.alpha_by_layer[0])
        assert 0.0 <= st.alpha_by_layer[0] <= 1.25
        assert st.alpha_by_layer[0] < 0.20

        # Simulate tight NVMe budget (R_target = 2 < 8 misses) and verify PI raises alpha > 0.20!
        pager._target_misses[0] = 2.0
        pager.d_alpha.fill_(0.20)
        pager.d_integral.zero_()
        for _ in range(5):
            pager.emit_lookahead(0, q, index_table, hbm_table, kv_lengths, top_k=num_sealed)
            pager.attend_layer(
                0, q, hbm_table, kv_lengths, out_fc, scale=scale, q_pre_rope=q, top_k=num_sealed
            )
        torch.cuda.synchronize(device)
        st_tight = pager.stats()
        assert st_tight.alpha_by_layer[0] > 0.20
        assert st_tight.alpha_by_layer[0] <= 1.25
    finally:
        pager.close()
