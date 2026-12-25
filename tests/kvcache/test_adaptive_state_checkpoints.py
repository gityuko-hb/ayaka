"""Tests for adaptive recurrent state checkpointing, priority eviction, and hybrid disk restore."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model import ModelConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.kvcache.state_slots import StateCheckpointStore
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from pathlib import Path

torch: Any = pytest.importorskip("torch")

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("slot_mib", "budget_mib", "prompt_tokens"),
    [
        (61.875, 512, 131_072),
        (61.875, 512, 262_144),
        (61.875, 512, 524_288),
        (61.875, 512, 1_000_000),
        (61.875, 2048, 1_000_000),
        (147.75, 512, 1_000_000),
        (147.75, 2048, 1_000_000),
    ],
)
def test_adaptive_policy_drastically_reduces_copy_traffic_without_mid_prefill_evictions(
    slot_mib: float, budget_mib: int, prompt_tokens: int
) -> None:
    """Adaptive checkpointing bounds 128K-1M copy traffic to the retained budget with 0 thrash."""
    slot_bytes = int(slot_mib * 1024 * 1024)
    max_bytes = budget_mib * 1024 * 1024
    prompt_blocks = prompt_tokens // 16

    fixed = StateCheckpointStore(max_bytes, stride_blocks=64, policy="fixed", slot_bytes=slot_bytes)
    adaptive = StateCheckpointStore(
        max_bytes, stride_blocks=64, policy="adaptive", slot_bytes=slot_bytes
    )

    fixed_plan = fixed.plan_prompt_checkpoints(prompt_blocks)
    adaptive_plan = adaptive.plan_prompt_checkpoints(prompt_blocks)

    # Adaptive must emit strictly fewer checkpoints than fixed stride=64 at 128K..1M.
    assert len(adaptive_plan) < len(fixed_plan)
    # Prompt tail boundary must always be preserved for next-turn continuation.
    assert (prompt_blocks - 2) in adaptive_plan

    # Simulate cold prefill writes under each policy.
    for idx in fixed_plan:
        fixed.put(idx.to_bytes(16, "little"), b"x", slot_bytes)
    for idx in adaptive_plan:
        prio = 1 if idx == prompt_blocks - 2 else 0
        adaptive.put(idx.to_bytes(16, "little"), b"x", slot_bytes, priority=prio)

    st_fixed = fixed.stats()
    st_adaptive = adaptive.stats()

    # Adaptive never wastes D2H copies on checkpoints that evict during the same cold prefill!
    assert st_adaptive.evictions == 0
    assert st_adaptive.bytes_copied <= max_bytes
    assert st_adaptive.bytes_copied < st_fixed.bytes_copied
    if prompt_tokens == 1_000_000 and budget_mib == 512:
        # At 1M tokens / 512 MiB, fixed stride=64 wastes >98% of copies; adaptive cuts >100x!
        assert st_fixed.bytes_copied / st_adaptive.bytes_copied > 100.0
    fixed.check_integrity()
    adaptive.check_integrity()


def test_priority_and_pinning_protect_system_prompt_checkpoints() -> None:
    """Frequently hit and pinned checkpoints survive eviction by transient history entries."""
    store = StateCheckpointStore(max_bytes=300, stride_blocks=64, policy="adaptive")
    sys_digest = b"S" * 16
    turn_digest = b"T" * 16
    mid1 = b"1" * 16
    mid2 = b"2" * 16
    mid3 = b"3" * 16

    assert store.put(sys_digest, "sys", 100, priority=0)
    assert store.pin(sys_digest)
    assert store.put(turn_digest, "turn", 100, priority=1)
    assert store.put(mid1, "m1", 100, priority=0)

    # Adding mid2 must evict lowest-priority unhit mid1, keeping pinned sys & priority-1 turn.
    assert store.put(mid2, "m2", 100, priority=0)
    assert store.contains(sys_digest)
    assert store.contains(turn_digest)
    assert not store.contains(mid1)
    assert store.contains(mid2)

    # Touching mid2 gives it hit_tier=1; adding mid3 then evicts unhit mid3? No, mid3 enters and
    # evicts lowest unpinned (mid2 has prio=0, hit=1 < turn prio=1).
    assert store.get(mid2) == "m2"
    assert store.put(mid3, "m3", 100, priority=0)
    assert store.contains(sys_digest)
    assert store.contains(turn_digest)
    assert not store.contains(mid2)
    assert store.contains(mid3)

    st = store.stats()
    assert st.pinned_count == 1
    assert st.evictions == 2
    assert st.hits == 1
    store.check_integrity()


def test_hybrid_qwen3_5_disk_prefix_restart_and_corruption_fallback(tmp_path: Path) -> None:
    """Hybrid GDN + full-attention engine persists KV+GDN state to SSD and survives restart."""
    from ayaka.engine.build import build_engine
    from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from ayaka.ops.backend import load_backend
    from tiny_model import tiny_tokenizer
    from tokenizer_fakes import FakeTokenizer

    safetensors: Any = pytest.importorskip("safetensors.torch")
    model_dir = tmp_path / "model"
    disk_dir = tmp_path / "disk"
    model_dir.mkdir()

    raw_cfg: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": FakeTokenizer().vocab_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        },
    }
    cfg = ModelConfig.from_hf_config(raw_cfg)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model = Qwen3_5ForConditionalGeneration(cfg, ops=ops, dtype=DType.FP32)
    gen = torch.Generator().manual_seed(77)
    state = {
        spec.name: torch.randn(spec.shape, generator=gen) * 0.08
        for spec in model.checkpoint_specs()
    }
    (model_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    safetensors.save_file(state, str(model_dir / "model.safetensors"))

    engine_cfg = EngineConfig(
        source=ModelSourceConfig(str(model_dir), offline=True),
        device=DeviceConfig(device="cpu", dtype=DType.FP32),
        cache=CacheConfig(
            block_size=4,
            num_blocks=48,
            prefix_cache=True,
            state_checkpoint_stride=4,
            state_checkpoint_max_bytes=8 * 1024 * 1024,
            state_checkpoint_policy="adaptive",
        ),
        scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=32),
        host_memory=HostMemoryConfig(disk_kv_dir=str(disk_dir), disk_kv_max_mb=16),
    )

    def _run_one(engine: Any, prompt: str, *, cache: bool = True) -> tuple[int, tuple[int, ...]]:
        rid = RequestId("req")
        engine.add_request(
            GenerateRequest(
                request_id=rid,
                prompt=prompt,
                prefix_cache=cache,
                sampling=SamplingParams(temperature=0.0, max_tokens=5, ignore_eos=True),
            )
        )
        outs = []
        while engine.has_unfinished:
            outs.extend(engine.step())
        final = [o for o in outs if o.request_id == rid and o.finished][-1]
        return final.usage.cached_tokens, final.outputs[0].token_ids

    prompt = "abcdefghijklmnopqrstuvwxyz0123456789"  # 37 tokens -> 9 full blocks of 4
    followup = prompt[:33] + "XYZ!"

    # 1. Cold run populates KV blocks + GDN state checkpoints on SSD.
    eng1 = build_engine(engine_cfg, tokenizer=tiny_tokenizer())
    try:
        cold_cached, cold_ids = _run_one(eng1, prompt)
        assert cold_cached == 0
        _, expected_followup = _run_one(eng1, followup, cache=False)
        assert eng1.kv.disk_prefix is not None
        eng1.kv.disk_prefix.flush()
        assert eng1.kv.state_checkpoints is not None
        assert eng1.kv.state_checkpoints.stats().disk_writes >= 1
    finally:
        eng1.shutdown()

    gdn_files = sorted(disk_dir.glob("gdn_*.ayk"))
    assert len(gdn_files) >= 1

    # 2. Fresh process restart restores aligned KV + GDN state from SSD with exact token parity!
    eng2 = build_engine(engine_cfg, tokenizer=tiny_tokenizer())
    try:
        warm_cached, warm_ids = _run_one(eng2, prompt)
        assert warm_cached > 0
        assert warm_ids == cold_ids
        fu_cached, fu_ids = _run_one(eng2, followup)
        assert fu_cached > 0
        assert fu_ids == expected_followup
        assert eng2.kv.state_checkpoints is not None
        st = eng2.kv.state_checkpoints.stats()
        assert st.disk_restores >= 1
        assert st.restored_tokens > 0
    finally:
        eng2.shutdown()

    # 3. Corrupt all GDN state files on disk -> must reject cleanly & fall back to exact cold!
    for path in gdn_files:
        raw_bytes = bytearray(path.read_bytes())
        raw_bytes[32] ^= 0xFF
        path.write_bytes(raw_bytes)

    eng3 = build_engine(engine_cfg, tokenizer=tiny_tokenizer())
    try:
        corrupt_cached, corrupt_ids = _run_one(eng3, prompt)
        assert corrupt_cached == 0
        assert corrupt_ids == cold_ids
    finally:
        eng3.shutdown()


@pytest.mark.unit
@pytest.mark.parametrize("prompt_blocks", [200, 2048, 8176, 62_500])
@pytest.mark.parametrize("capacity", [3, 8, 33])
def test_adaptive_checkpoints_bound_the_work_of_an_edit_near_the_end(
    prompt_blocks: int, capacity: int
) -> None:
    """An edit recomputes a bounded multiple of its own suffix, not half of a long prompt."""
    slot = 100
    store = StateCheckpointStore(
        capacity * slot, stride_blocks=64, policy="adaptive", slot_bytes=slot
    )
    plan = store.plan_prompt_checkpoints(prompt_blocks)
    assert len(plan) <= capacity
    assert 63 in plan
    assert prompt_blocks - 2 in plan
    for idx, digest in enumerate(plan):
        assert store.put(idx.to_bytes(4, "little"), digest, slot)
    assert store.evictions == 0

    ratio = max(2.0, (prompt_blocks / 64) ** (1 / (capacity - 2)))
    for edited_pct in (1, 5, 10, 25):
        edit = max(64, prompt_blocks * edited_pct // 100)
        first_changed = prompt_blocks - edit
        restore = max((b + 1 for b in plan if b < first_changed), default=0)
        recomputed = prompt_blocks - restore
        assert recomputed <= max(ratio * edit, 0) + 2 * 64


@pytest.mark.unit
def test_restart_partial_prefix_reuses_vram_blocks_with_disk_gdn_checkpoint(
    tmp_path: Path,
) -> None:
    """After restart, shorter prefix reuses VRAM KV when its GDN state is on SSD."""
    from ayaka.core.types import KVLayoutKind
    from ayaka.kvcache.disk_prefix import DiskPrefix
    from ayaka.kvcache.disk_store import DiskKVStore
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
    from ayaka.kvcache.prefix.hashing import ChainRoot
    from ayaka.kvcache.state_slots import StateSlotPool
    from ayaka.kvcache.storage.pool import KVPool
    from ayaka.kvcache.storage.spec import KVGroup, KVSpec
    from ayaka.utils.dtypes import DType

    model_dir = tmp_path / "model"
    disk_dir = tmp_path / "disk"
    model_dir.mkdir()
    safetensors: Any = pytest.importorskip("safetensors.torch")
    safetensors.save_file({"w": torch.zeros(1)}, str(model_dir / "model.safetensors"))
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=4,
        block_size=4,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    group = KVGroup(layer_ids=(0,), spec=spec)
    prefix = HashPrefixCache(ChainRoot("m", "fp32", "raw", 4))
    pool = KVPool(group, 32, device="cpu")
    state_slots = StateSlotPool(4)
    ckpts = StateCheckpointStore(1024, stride_blocks=4, policy="adaptive")
    kv = KVCacheManager(
        (group,),
        [32],
        max_requests=2,
        max_blocks_per_request=32,
        prefix=prefix,
        state_slots=state_slots,
        state_checkpoints=ckpts,
    )
    kv.attach_storage((pool,))
    store = DiskKVStore(disk_dir, max_bytes=16 * 1024 * 1024)
    disk = DiskPrefix(store, model_dir, "id-1", async_writes=False)
    kv.attach_disk(disk)
    ckpts.attach_disk(disk, encoder=lambda obj: bytes(obj), decoder=lambda raw: raw)  # type: ignore[arg-type]

    # 10 blocks (40 tokens); persist KV blocks 0..9 and GDN states at block 3 & 8.
    tokens_long = list(range(1, 45))
    digests = prefix.digests(prefix.root(None), tokens_long)
    for b in range(10):
        raw_kv = (
            torch.full((1, 4, 1, 4), float(b + 1)),
            torch.full((1, 4, 1, 4), float(b + 101)),
        )
        disk.write(digests[b], raw_kv)
    # Persist GDN state for block 3 and block 8 to SSD, leaving RAM empty.
    assert ckpts.put(digests[3], b"state-blk3", 10, persist=True)
    assert ckpts.put(digests[8], b"state-blk8", 10, persist=True)
    ckpts.clear()

    try:
        # Request 1 (restart): long prompt promotes KV blocks 0..8 into VRAM + GDN state 8 into RAM.
        m1 = kv.match_and_promote_prefix(tokens_long, None)
        assert m1 is not None
        assert m1.num_blocks == 9
        assert ckpts.contains(digests[8])
        assert not ckpts.contains(digests[3])

        # Request 2 shares only blocks 0..5 (24 tokens). KV blocks 0..5 are already in VRAM,
        # while GDN state at block 3 exists ONLY on SSD. Must reuse VRAM KV and restore state 3!
        tokens_short = [*tokens_long[:24], 999, 998, 997]
        m2 = kv.match_and_promote_prefix(tokens_short, None)
        assert m2 is not None
        assert m2.num_blocks == 4
        assert m2.num_tokens == 16
        assert ckpts.contains(digests[3])
        assert ckpts.stats().disk_restores == 2
    finally:
        disk.close()


@pytest.mark.unit
def test_prepare_disk_prefix_prefetches_when_gdn_state_only_on_disk(tmp_path: Path) -> None:
    """After restart (RAM empty, GDN state on SSD), prepare_disk_prefix must prefetch KV blocks."""
    from ayaka.core.types import KVLayoutKind
    from ayaka.kvcache.disk_prefix import DiskPrefix
    from ayaka.kvcache.disk_store import DiskKVStore
    from ayaka.kvcache.manager import KVCacheManager
    from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
    from ayaka.kvcache.prefix.hashing import ChainRoot
    from ayaka.kvcache.state_slots import StateSlotPool
    from ayaka.kvcache.storage.pool import KVPool
    from ayaka.kvcache.storage.spec import KVGroup, KVSpec
    from ayaka.utils.dtypes import DType

    model_dir = tmp_path / "model"
    disk_dir = tmp_path / "disk"
    model_dir.mkdir()
    safetensors: Any = pytest.importorskip("safetensors.torch")
    safetensors.save_file({"w": torch.zeros(1)}, str(model_dir / "model.safetensors"))
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=4,
        block_size=4,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    group = KVGroup(layer_ids=(0,), spec=spec)
    prefix = HashPrefixCache(ChainRoot("m", "fp32", "raw", 4))
    pool = KVPool(group, 32, device="cpu")
    state_slots = StateSlotPool(4)
    ckpts = StateCheckpointStore(1024, stride_blocks=4, policy="adaptive")
    kv = KVCacheManager(
        (group,),
        [32],
        max_requests=2,
        max_blocks_per_request=32,
        prefix=prefix,
        state_slots=state_slots,
        state_checkpoints=ckpts,
    )
    kv.attach_storage((pool,))
    store = DiskKVStore(disk_dir, max_bytes=16 * 1024 * 1024)
    disk = DiskPrefix(store, model_dir, "id-1", async_writes=False)
    kv.attach_disk(disk)
    ckpts.attach_disk(disk, encoder=lambda obj: bytes(obj), decoder=lambda raw: raw)  # type: ignore[arg-type]

    tokens = list(range(1, 25))
    digests = prefix.digests(prefix.root(None), tokens)
    for b in range(5):
        disk.write(
            digests[b],
            (torch.full((1, 4, 1, 4), float(b + 1)), torch.full((1, 4, 1, 4), float(b + 51))),
        )
    assert ckpts.put(digests[3], b"state-blk3", 10, persist=True)
    ckpts.clear()

    try:
        # Must NOT short-circuit to True with zero prefetch submissions when GDN state is on SSD.
        calls: list[list[bytes]] = []
        orig_prefetch = disk.prefetch

        def _spy(ds: Any) -> bool:
            calls.append(list(ds))
            return orig_prefetch(ds)

        disk.prefetch = _spy  # type: ignore[method-assign]
        kv.prepare_disk_prefix(tokens, None)
        assert len(calls) == 1
        assert calls[0] == list(digests[:4])
    finally:
        disk.close()
