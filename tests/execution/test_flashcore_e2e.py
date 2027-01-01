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

    # 3. Dense GQA (Llama / Qwen2 / Qwen3) — including explicit full group.layer_ids=(0..15)
    sched_dense = LookaheadSchedule.from_model_config(
        _base_model_cfg(num_layers=16), paged_layer_ids=tuple(range(16))
    )
    assert sched_dense.family == "dense_gqa"
    assert sched_dense.lookahead == 2
    assert sched_dense.num_banks == 3
    assert sched_dense.paged_layers == tuple(range(2, 16))
    assert not sched_dense.is_paged_layer(0)
    assert not sched_dense.is_paged_layer(1)
    assert sched_dense.is_paged_layer(2)
    assert sched_dense.layer_to_pool_idx[2] == 2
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


@pytest.mark.gpu
def test_flashcore_multilayer_dedup_isolation_default_topk128_and_bg_backpressure(
    tmp_path: Path,
) -> None:
    """Verify Blockers #2, #3, #4, #6, #7, #8, #9 on GPU."""
    torch = pytest.importorskip("torch")
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA + native kernels required")

    torch.manual_seed(7)
    device = torch.device("cuda")
    num_layers = 2
    num_heads = 8
    num_kv_heads = 2
    head_dim = 128
    block_size = 16
    num_blocks = 24

    spec = SealKVSpec(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    # Tight HBM sealed pool (num_sealed_blocks=12) < max_persistent_blocks=64 (Blocker #7)
    pool = SealKVPool(
        spec,
        num_raw_blocks=num_blocks + 4,
        num_sealed_blocks=num_blocks + 4,
        device=device,
    )
    cfg = _base_model_cfg(
        architecture="Qwen3_5ForCausalLM",
        num_layers=8,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layer_types=tuple(
            "full_attention" if i in (3, 7) else "linear_attention" for i in range(8)
        ),
    )
    schedule = LookaheadSchedule.from_model_config(cfg)
    # Blocker #3: default top_k_blocks=128 with tiny bg_write_slots=4 (Blocker #4 stress)
    pager = FlashCorePager(
        pool,
        schedule=schedule,
        arena_path=tmp_path / "flashcore_blockers.arena",
        arena_bytes=8 * 1024 * 1024,
        max_batch=2,
        max_blocks=256,
        top_k_blocks=128,
        max_persistent_blocks=64,
        slots_per_bank=64,
        bg_write_slots=4,
        index_per_kv_head=True,
        rope_dim=64,
    )
    try:
        # Distinct KV data on Layer 0 vs Layer 1
        for li in range(num_layers):
            buf = pool.buffers(li)
            buf.raw_k[1 : num_blocks + 1].copy_(
                torch.randn(
                    num_blocks,
                    block_size,
                    num_kv_heads,
                    head_dim,
                    device=device,
                    dtype=torch.bfloat16,
                )
                * (0.3 if li == 0 else 0.7)
                + (1.0 if li == 1 else -1.0)
            )
            buf.raw_v[1 : num_blocks + 1].copy_(
                torch.randn(
                    num_blocks,
                    block_size,
                    num_kv_heads,
                    head_dim,
                    device=device,
                    dtype=torch.bfloat16,
                )
                * 0.3
                + (2.0 if li == 1 else -2.0)
            )
        src_raw = torch.arange(2, num_blocks, dtype=torch.int32, device=device)
        dst_sealed = torch.arange(1, num_blocks - 1, dtype=torch.int32, device=device)
        pool.seal_blocks_all_layers(src_raw, dst_sealed)

        # Blocker #2 + #4: batch-spill 22 blocks (> bg_write_slots=4) with same digest on L0 & L1!
        shared_digests = [f"prefix-blk-{i:04d}!".encode()[:16] for i in range(len(dst_sealed))]
        offs_l0 = pager.spill_sealed_blocks_batch(0, dst_sealed.tolist(), digests16=shared_digests)
        offs_l1 = pager.spill_sealed_blocks_batch(
            1, dst_sealed.tolist(), digests16=shared_digests, drain=True
        )
        # Every layer 1 offset MUST differ from layer 0 offset despite identical token digests!
        for o0, o1 in zip(offs_l0, offs_l1, strict=True):
            assert o0 != o1, "Blocker #2 regression: layer 1 aliased layer 0 arena offset!"
        # Blocker #4: ALL 44 spilled blocks through 4 bg_write_slots must pass HW CRC32C!
        for sid, dig in zip(dst_sealed.tolist(), shared_digests, strict=True):
            assert pager.verify_spilled_block(0, sid, expected_digest16=dig) is True
            assert pager.verify_spilled_block(1, sid, expected_digest16=dig) is True

        # Blocker #3 (top_k=128 zero OOB) + Layer 1 parity check
        spilled = dst_sealed.tolist()[:10]
        full_row = [1] + [-sid for sid in dst_sealed.tolist()] + [num_blocks]
        hbm_row = [0 if (e < 0 and (-e) in spilled) else e for e in full_row]
        idx_bt = torch.tensor([full_row], dtype=torch.int32, device=device)
        hbm_bt = torch.tensor([hbm_row], dtype=torch.int32, device=device)
        kv_lens = torch.tensor([num_blocks * block_size], dtype=torch.int32, device=device)

        q = torch.randn(1, num_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.4
        out_ref_l1 = torch.empty_like(q)
        pool.decode_attend(1, q, idx_bt, kv_lens, out_ref_l1, scale=1.0 / math.sqrt(head_dim))

        out_fc_l1 = torch.empty_like(q)
        pager.wake()
        pager.emit_lookahead(1, q, idx_bt, hbm_bt, kv_lens, top_k=128)
        pager.attend_layer(
            1,
            q,
            hbm_bt,
            kv_lens,
            out_fc_l1,
            scale=1.0 / math.sqrt(head_dim),
            q_pre_rope=q,
            top_k=128,
            update_pure_cache=True,
        )
        torch.cuda.synchronize(device)
        out_ref_l0 = torch.empty_like(q)
        pool.decode_attend(0, q, idx_bt, kv_lens, out_ref_l0, scale=1.0 / math.sqrt(head_dim))
        err_l1 = (out_fc_l1.float() - out_ref_l1.float()).abs().max().item()
        diff_vs_l0 = (out_fc_l1.float() - out_ref_l0.float()).abs().max().item()
        assert err_l1 <= 2e-2, f"Layer 1 parity failed (dedup corruption or OOB): {err_l1}"
        assert diff_vs_l0 > 1.0, f"Layer 1 output suspiciously close to Layer 0: {diff_vs_l0}"

        # Critical #6: Verify genuine In-Cache Reselection swaps U_L = R_HBM U P_UVA!
        # Use small top_k=4, pass q_est favoring cold blocks, then real q favoring HBM blocks!
        # Craft opposite queries so lookahead picks cold blocks but real q_L swaps them for HBM!
        for sid in dst_sealed.tolist():
            # Evicted (cold) blocks 1..10 have negative mean, HBM blocks 11..22 have positive mean
            sign_val = -2.0 if sid <= 10 else 2.0
            pool.buffers(0).raw_k[sid + 1].fill_(sign_val)
        pool.seal_blocks_all_layers(src_raw, dst_sealed)
        pager.spill_sealed_blocks_batch(0, dst_sealed.tolist()[:10], drain=True)
        q_cold = torch.full((1, num_heads, head_dim), -1.0, device=device, dtype=torch.bfloat16)
        q_hot = torch.full((1, num_heads, head_dim), 1.0, device=device, dtype=torch.bfloat16)
        pager.d_alpha.zero_()
        pager.d_gamma.zero_()
        out_swap = torch.empty_like(q_hot)
        pager.emit_lookahead(0, q_cold, idx_bt, hbm_bt, kv_lens, top_k=4)
        pager.attend_layer(
            0, q_hot, hbm_bt, kv_lens, out_swap, scale=1.0 / math.sqrt(head_dim), top_k=4
        )
        torch.cuda.synchronize(device)
        assert int(pager._d_cand_counts[0, 0].item()) > 4, "Reselection candidates lacked R_HBM!"
        assert pager.stats().reselect_swaps_total > 0, "In-Cache Reselection was a no-op!"

        # High #9: DeepSeek MLA head_dim=576 query_blend_rht works cleanly
        q_mla = torch.randn(2, 1, 576, device=device, dtype=torch.bfloat16)
        signs_mla = torch.ones(576, device=device, dtype=torch.float32)
        q_mla_rot = torch.empty((2, 1, 576), device=device, dtype=torch.float32)
        q_rn = torch.empty((2, 1), device=device, dtype=torch.float32)
        q_nn = torch.empty((2, 1), device=device, dtype=torch.float32)
        cuda_kernels.flashcore_query_blend_rht(
            q_mla,
            None,
            None,
            signs_mla,
            q_mla_rot,
            q_rope_norm_out=q_rn,
            q_nope_norm_out=q_nn,
            rotary_dim=64,
        )
        torch.cuda.synchronize(device)
        assert torch.isfinite(q_mla_rot).all()
        assert torch.allclose(q_rn, q_mla[..., :64].float().norm(dim=-1), atol=1e-3, rtol=1e-3)
        assert torch.allclose(q_nn, q_mla[..., 64:].float().norm(dim=-1), atol=1e-3, rtol=1e-3)
    finally:
        pager.close()


@pytest.mark.gpu
def test_flashcore_engine_wiring_dense_over_vram_eviction(tmp_path: Path) -> None:
    """Verify Blocker #1 + Critical #5 + Critical #7 end-to-end through LlamaForCausalLM + hook."""
    torch = pytest.importorskip("torch")
    from ayaka.core.types import ForwardMode
    from ayaka.execution.graph import make_flashcore_layer_end_hook
    from ayaka.kvcache.sealkv_manager import SealKVSessionManager
    from ayaka.layers.context import ForwardContext
    from ayaka.models.llama import LlamaForCausalLM
    from ayaka.ops.attention import AttentionMetadata
    from ayaka.ops.backend import load_backend
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA + native kernels required")

    torch.manual_seed(11)
    device = torch.device("cuda")
    cfg = _base_model_cfg(
        architecture="LlamaForCausalLM",
        vocab_size=256,
        hidden_size=128,
        num_layers=4,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=64,
        intermediate_size=256,
    )
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16)
    model = LlamaForCausalLM(cfg, ops=ops, dtype=DType.BF16, device=device)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.02)

    spec = SealKVSpec(
        num_layers=4,
        num_kv_heads=2,
        head_dim=64,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=SEALKV_K4V2_CODEC,
        sink_blocks=1,
        window_blocks=1,
    )
    # Constrained HBM pool (5 sealed slots) while prompt seals 8 blocks -> forces NVMe eviction!
    pool = SealKVPool(spec, num_raw_blocks=20, num_sealed_blocks=6, device=device)
    schedule = LookaheadSchedule.from_model_config(cfg, paged_layer_ids=(0, 1, 2, 3))
    # Dense d=2: layers 0, 1 stay HBM-resident; layers 2, 3 are paged (triggers at layers 0, 1)
    assert schedule.paged_layers == (2, 3)
    pager = FlashCorePager(
        pool,
        schedule=schedule,
        arena_path=tmp_path / "dense_wired.arena",
        arena_bytes=8 * 1024 * 1024,
        max_batch=2,
        max_blocks=32,
        top_k_blocks=16,
        max_persistent_blocks=32,
    )
    mgr = SealKVSessionManager(pool, model_id="tiny-llama", flashcore_pager=pager)
    try:
        # 10 blocks = 160 tokens -> 1 sink + 8 sealed middle (> 5 HBM slots!) + 1 window
        prompt = [10 + (i % 200) for i in range(160)]
        mgr.admit("r0", prompt, allocate_tokens=160)
        layer_map = {0: 0, 1: 1, 2: 2, 3: 3}

        # Prefill in two 80-token chunks, sealing after each chunk so HBM evicts to NVMe!
        for start in (0, 80):
            tok_t = torch.tensor(prompt[start : start + 80], dtype=torch.int64, device=device)
            pos_t = torch.arange(start, start + 80, dtype=torch.int32, device=device)
            req_row = torch.zeros(80, dtype=torch.int32, device=device)
            view = mgr.make_step_view(
                ["r0"], layer_map, [start + 80], req_row, pos_t, is_decode=False, host_rows=(80,)
            )
            dummy_meta = AttentionMetadata(
                mode=ForwardMode.PREFILL,
                block_size=16,
                rows_per_request=torch.tensor([80], dtype=torch.int32, device=device),
                request_of_row=req_row,
                positions=pos_t,
                slot_mapping=torch.zeros(80, dtype=torch.int64, device=device),
                kv_lengths=torch.tensor([start + 80], dtype=torch.int32, device=device),
                block_table=torch.zeros((1, 16), dtype=torch.int32, device=device),
                plan=None,
            )
            ctx = ForwardContext(attention=dummy_meta, kv_buffers={}, sealkv=view)
            with torch.inference_mode():
                _ = model(tok_t, ctx)
            mgr.seal_eligible("r0", computed_tokens=start + 80)

        assert mgr.evicted_to_nvme_count > 0, "Constrained HBM should have evicted sealed blocks!"
        pager.drain_spills(timeout_ms=5000)

        # Decode 3 tokens with REAL make_flashcore_layer_end_hook wired into ForwardContext!
        for step_i in range(3):
            pos_val = 160 + step_i
            mgr.append_tokens("r0", [42 + step_i])
            tok_t = torch.tensor([42 + step_i], dtype=torch.int64, device=device)
            pos_t = torch.tensor([pos_val], dtype=torch.int32, device=device)
            req_row = torch.zeros(1, dtype=torch.int32, device=device)
            view = mgr.make_step_view(
                ["r0"],
                layer_map,
                [pos_val + 1],
                req_row,
                pos_t,
                is_decode=True,
                flashcore_active=True,
            )
            hook = make_flashcore_layer_end_hook(model, view, pager)
            assert hook is not None
            pager.wake()
            dummy_meta = AttentionMetadata(
                mode=ForwardMode.DECODE,
                block_size=16,
                rows_per_request=torch.tensor([1], dtype=torch.int32, device=device),
                request_of_row=req_row,
                positions=pos_t,
                slot_mapping=torch.zeros(1, dtype=torch.int64, device=device),
                kv_lengths=torch.tensor([pos_val + 1], dtype=torch.int32, device=device),
                block_table=torch.zeros((1, 16), dtype=torch.int32, device=device),
                plan=None,
            )
            ctx = ForwardContext(
                attention=dummy_meta, kv_buffers={}, sealkv=view, on_layer_end=hook
            )
            with torch.inference_mode():
                hidden = model(tok_t, ctx)
            assert torch.isfinite(hidden).all()

        torch.cuda.synchronize(device)
        st = pager.stats()
        assert st.daemon_stats.total_errors == 0
        # 3 decode steps x 2 paged layers (layers 2 and 3) = 6 daemon requests!
        assert st.daemon_stats.total_requests >= 6
        assert st.daemon_stats.total_pages_read > 0, "Expected real NVMe SuperPage reads!"
    finally:
        mgr.close()


@pytest.mark.gpu
def test_flashcore_pager_verify_crc_live_read_and_calibrate(tmp_path: Path) -> None:
    """FlashCorePager(verify_crc=True) calibrates cleanly and flags corrupted live NVMe reads."""
    import torch

    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not torch.cuda.is_available() or not cuda_kernels.is_available():
        pytest.skip("CUDA + native kernels required")

    torch.manual_seed(99)
    device = torch.device("cuda")
    num_layers, num_heads, num_kv_heads, head_dim = 2, 8, 2, 128
    block_size, sink_blocks, window_blocks, num_sealed = 16, 1, 1, 8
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
        num_raw_blocks=total_blocks + 4,
        num_sealed_blocks=num_sealed + 4,
        device=device,
    )
    cfg = _base_model_cfg(
        architecture="Qwen3_5ForCausalLM",
        num_layers=8,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layer_types=tuple(
            "full_attention" if i in (3, 7) else "linear_attention" for i in range(8)
        ),
    )
    schedule = LookaheadSchedule.from_model_config(cfg)
    arena_path = tmp_path / "flashcore_crc.arena"
    pager = FlashCorePager(
        pool,
        schedule=schedule,
        arena_path=arena_path,
        arena_bytes=4 * 1024 * 1024,
        max_batch=1,
        max_blocks=32,
        top_k_blocks=num_sealed,
        slots_per_bank=16,
        index_per_kv_head=True,
        rope_dim=0,
        verify_crc=True,
    )
    try:
        assert pager.verify_crc is True
        assert pager.daemon.verify_crc is True

        raw_ids = list(range(1, total_blocks + 1))
        for li in range(num_layers):
            buf = pool.buffers(li)
            buf.raw_k[1 : total_blocks + 1].normal_(0.0, 0.25)
            buf.raw_v[1 : total_blocks + 1].normal_(0.0, 0.25)
        src_raw = torch.tensor(
            raw_ids[sink_blocks : sink_blocks + num_sealed], dtype=torch.int32, device=device
        )
        dst_sealed = torch.arange(1, num_sealed + 1, dtype=torch.int32, device=device)
        pool.seal_blocks_all_layers(src_raw, dst_sealed)

        spilled = [1, 3, 5, 7]
        offs = pager.spill_sealed_blocks_batch(0, spilled, drain=True)
        assert all(pager.verify_spilled_block(0, sid) for sid in spilled)

        # Synthetic zero-page calibration probe must not trigger false CRC errors.
        pager.calibrate_targets()
        assert pager.daemon.verify_crc is True
        assert pager.stats().daemon_stats.total_errors == 0

        full_row = (
            raw_ids[:sink_blocks]
            + [-sid for sid in range(1, num_sealed + 1)]
            + raw_ids[sink_blocks + num_sealed :]
        )
        hbm_row = [0 if (e < 0 and (-e) in spilled) else e for e in full_row]
        idx_bt = torch.tensor([full_row], dtype=torch.int32, device=device)
        hbm_bt = torch.tensor([hbm_row], dtype=torch.int32, device=device)
        kv_lens = torch.tensor([kv_len], dtype=torch.int32, device=device)
        q = torch.randn(1, num_heads, head_dim, device=device, dtype=torch.bfloat16) * 0.5
        out = torch.empty_like(q)

        pager.wake()
        pager.emit_lookahead(0, q, idx_bt, hbm_bt, kv_lens, top_k=num_sealed)
        pager.attend_layer(0, q, hbm_bt, kv_lens, out, scale=scale, top_k=num_sealed)
        torch.cuda.synchronize(device)
        out_clean_1 = out.clone()
        assert pager.stats().daemon_stats.total_errors == 0
        assert pager.daemon.doorbell_error_code(0) == 0

        pager.emit_lookahead(0, q, idx_bt, hbm_bt, kv_lens, top_k=num_sealed)
        pager.attend_layer(0, q, hbm_bt, kv_lens, out, scale=scale, top_k=num_sealed)
        torch.cuda.synchronize(device)
        assert torch.equal(out, out_clean_1)

        # Flip 1 bit in spilled block 1 on disk -> live decode read must detect CRC mismatch.
        with arena_path.open("r+b") as fh:
            fh.seek(offs[0] + 128)
            orig = fh.read(1)
            fh.seek(offs[0] + 128)
            fh.write(bytes([orig[0] ^ 0x01]))
        assert pager.verify_spilled_block(0, spilled[0]) is False

        # Eager attend_layer with verify_crc=True must fail fast and leave out untouched.
        sentinel = torch.full_like(out, 123.0)
        out.copy_(sentinel)
        pager.emit_lookahead(0, q, idx_bt, hbm_bt, kv_lens, top_k=num_sealed)
        with pytest.raises(RuntimeError, match="error_code=-74"):
            pager.attend_layer(0, q, hbm_bt, kv_lens, out, scale=scale, top_k=num_sealed)
        assert torch.equal(out, sentinel)
        assert pager.daemon.doorbell_error_code(0) == -74
        assert pager.stats().daemon_stats.total_errors >= 1

        # CUDA graph replay: device guard zeroes cold_counts/promo_counts without hanging, and
        # check_io_errors() surfaces -74 after graph synchronization.
        capture_stream = torch.cuda.Stream(device=device)
        graph = torch.cuda.CUDAGraph()
        out_graph = torch.empty_like(q)
        with torch.cuda.graph(graph, stream=capture_stream):
            pager.emit_lookahead(0, q, idx_bt, hbm_bt, kv_lens, top_k=num_sealed)
            pager.attend_layer(0, q, hbm_bt, kv_lens, out_graph, scale=scale, top_k=num_sealed)
        graph.replay()
        torch.cuda.synchronize(device)
        assert int(pager._d_cold_counts[0, 0]) == 0
        assert int(pager._d_promo_counts[0, 0]) == 0
        with pytest.raises(RuntimeError, match="error_code=-74"):
            pager.check_io_errors()

        # Restore the flipped bit -> recovery read succeeds and matches clean output bit-for-bit.
        with arena_path.open("r+b") as fh:
            fh.seek(offs[0] + 128)
            fh.write(orig)
        assert pager.verify_spilled_block(0, spilled[0]) is True

        pager.emit_lookahead(0, q, idx_bt, hbm_bt, kv_lens, top_k=num_sealed)
        pager.attend_layer(0, q, hbm_bt, kv_lens, out, scale=scale, top_k=num_sealed)
        torch.cuda.synchronize(device)
        assert pager.daemon.doorbell_error_code(0) == 0
        pager.check_io_errors()
        assert torch.equal(out, out_clean_1)
    finally:
        pager.close()
