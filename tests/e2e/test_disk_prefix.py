"""A hit must describe data actually present in the live physical KV pool."""

from __future__ import annotations

import hashlib
import io
import struct
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model import ModelConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import UnsupportedFeatureError
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import KVLayoutKind, RequestId
from ayaka.engine.build import _disk_prefix_identity, build_engine, plan_engine
from ayaka.kvcache.disk_prefix import DiskPrefix, _hash_safetensors_fast
from ayaka.kvcache.disk_store import DiskKVStore
from ayaka.kvcache.host_store import HostKVStore
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.kvcache.storage.pool import KVPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.scheduler.planning import grant_chunk
from ayaka.scheduler.request import Request
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

from gpt2_support import tiny_config, write_checkpoint  # noqa: E402
from tiny_model import (  # noqa: E402
    tiny_engine_config,
    tiny_gpt2_state,
    tiny_tokenizer,
    write_tiny_gpt2,
)

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.engine.core import EngineCore


def _generate(
    engine: EngineCore, prompt: str, *, salt: str = "tenant", cache: bool = True
) -> tuple[int, list[int]]:
    engine.add_request(
        GenerateRequest(
            request_id=RequestId("request"),
            prompt=prompt,
            cache_salt=salt,
            prefix_cache=cache,
            sampling=SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True),
        ),
        stream=True,
    )
    ids: list[int] = []
    cached = -1
    while engine.has_unfinished:
        for output in engine.step():
            assert not output.error
            ids.extend(output.outputs[0].token_ids)
            if output.finished:
                assert output.usage is not None
                cached = output.usage.cached_tokens
    assert len(ids) == 6
    engine.kv.check_integrity()
    return cached, ids


@pytest.mark.unit
def test_wrong_record_and_exhausted_quota_do_not_restore(tmp_path: Path) -> None:
    src = write_tiny_gpt2(tmp_path / "model").directory
    root = tmp_path / "disk"
    prefix = DiskPrefix(DiskKVStore(root, max_bytes=8192), src, "raw")
    blocks = (torch.ones(64, dtype=torch.bfloat16), torch.ones(64, dtype=torch.bfloat16))
    try:
        with pytest.raises(ValueError, match="quota identity"):
            prefix.write_raw(b"bad", b"payload", tenant=b"short")
        prefix.write(b"first", blocks)
        prefix.flush()
        first = next(root.glob("kv_*.ayk"))
        prefix.write(b"second", blocks)
        prefix.flush()
        second = next(path for path in root.glob("kv_*.ayk") if path != first)
        first.write_bytes(second.read_bytes())
        # Valid frame, valid CRC and width, but the wrong salted chain.
        assert prefix.read(b"first") is None
        assert not prefix.restore(b"short", blocks)
        assert torch.equal(blocks[0], torch.ones_like(blocks[0]))
        too_large = torch.ones(8192)
        prefix.write(b"large", (too_large, too_large))
        prefix.flush()
        assert prefix.read(b"large") is None
        assert prefix.stats().writes_completed == 2
        assert prefix.stats().writes_dropped == 1
        assert prefix.read(b"second") is not None
    finally:
        prefix.close()


@pytest.mark.unit
def test_async_disk_cost_gate_and_batched_host_promote(tmp_path: Path) -> None:
    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=7)
    directory = tmp_path / "disk"
    cfg = replace(
        tiny_engine_config(src, block_size=4, num_blocks=33, max_running=1),
        host_memory=HostMemoryConfig(
            enabled=True,
            max_host_kv_mb=4,
            pinned=False,
            allow_pageable=True,
            host_codec="raw",
            disk_kv_dir=str(directory),
            disk_kv_max_mb=4,
        ),
    )
    from ayaka.metrics.loggers import PrometheusStatLogger

    prompt = "a" * 64
    metrics = PrometheusStatLogger()
    engine = build_engine(cfg, tokenizer=tiny_tokenizer(), stat_loggers=(metrics,))
    try:
        cold, expected = _generate(engine, prompt)
        assert cold == 0
        disk = engine.kv.disk_prefix
        host = engine.kv.host_store
        assert disk is not None
        assert host is not None
        disk.flush()
        assert disk.stats().writes_completed >= 16

        # Force VRAM eviction into Host RAM, then return to trigger batched RAM promote.
        _generate(engine, "b" * 64)
        _generate(engine, "c" * 64)
        host.flush()
        assert _generate(engine, prompt) == (64, expected)
        tstats = engine.kv.tier_stats()
        assert tstats.ram_promoted_blocks >= 16
        assert tstats.ram_batch_promotes >= 1
        assert tstats.disk_promoted_blocks == 0
        disk.flush()
        sample = metrics.registry.get_sample_value
        for _ in range(2):
            assert sample("ayaka_kv_ram_promoted_blocks_total") == tstats.ram_promoted_blocks
            assert sample("ayaka_kv_ssd_writes_completed_total") == disk.stats().writes_completed
            assert sample("ayaka_kv_ssd_pending_bytes") == 0
    finally:
        engine.shutdown()

    # Restart with disk only and verify T_resume < T_cold cost gate behavior.
    disk_only = replace(
        tiny_engine_config(src, block_size=4, num_blocks=33, max_running=1),
        host_memory=HostMemoryConfig(disk_kv_dir=str(directory), disk_kv_max_mb=4),
    )
    engine = build_engine(disk_only, tokenizer=tiny_tokenizer())
    try:
        disk = engine.kv.disk_prefix
        assert disk is not None
        # Unrealistically fast prefill rate makes T_cold < T_resume -> cost gate skips SSD.
        disk.record_prefill_rate(1_000_000_000, 0.001)
        assert _generate(engine, prompt) == (0, expected)
        assert engine.kv.tier_stats().cost_gate_skips >= 1
        assert disk.stats().cost_gate_skips >= 1
    finally:
        engine.shutdown()


@pytest.mark.unit
def test_the_cost_gate_learns_what_a_restore_really_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayaka.kvcache import disk_prefix

    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=7)
    disk = disk_prefix.DiskPrefix(DiskKVStore(tmp_path / "disk"), src, "id", async_writes=False)
    pair = (torch.ones(2, 32 * 1024), torch.ones(2, 32 * 1024))
    size = 2 * pair[0].nbytes
    disk.record_prefill_rate(1600, 0.1)
    assert disk.should_restore(100, size, 16)  # 52 MB at the assumed rates: 50 ms against 100 ms
    try:
        now = [0.0]

        def clock() -> float:
            now[0] += 0.001  # each look at the clock is a millisecond later
            return now[0]

        monkeypatch.setattr("ayaka.kvcache.disk_prefix.time.perf_counter", clock)
        for _ in range(20):
            assert disk.restore(bytes(size), pair)
        # One block a millisecond is 100 ms for the prefix, no faster than computing it.
        assert not disk.should_restore(100, size, 16)
    finally:
        disk.close()


@pytest.mark.unit
def test_disk_prefix_restart_faults_and_isolation(tmp_path: Path) -> None:
    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=7)
    directory = tmp_path / "disk"
    cfg = replace(
        tiny_engine_config(src, block_size=4, num_blocks=33, max_running=1),
        host_memory=HostMemoryConfig(
            disk_kv_dir=str(directory), disk_kv_max_mb=2, disk_kv_tenant_max_mb=1
        ),
    )
    prompt = "a" * 64
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        cold, expected = _generate(engine, prompt)
        assert cold == 0
        store = engine.kv.disk_prefix
        assert store is not None
        store.flush()
        assert store.store.stats().writes >= 16
        _generate(engine, "b" * 64)
        _generate(engine, "c" * 64)
        assert _generate(engine, prompt) == (64, expected)
        assert store.store.stats().hits >= 16
    finally:
        engine.shutdown()

    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        assert _generate(engine, prompt) == (64, expected)
        assert _generate(engine, prompt, cache=False) == (0, expected)
        assert _generate(engine, prompt, salt="other") == (0, expected)
    finally:
        engine.shutdown()

    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        for path in directory.glob("kv_*.ayk"):
            path.write_bytes(b"truncated")
        assert _generate(engine, prompt) == (0, expected)
    finally:
        engine.shutdown()

    write_tiny_gpt2(src, seed=37)
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        assert _generate(engine, prompt)[0] == 0
    finally:
        engine.shutdown()


@pytest.mark.unit
def test_disk_prefix_rejects_gguf_short_reads_and_closed_sync_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = DiskKVStore(tmp_path / "disk", max_bytes=16384)
    try:
        gguf_file = tmp_path / "model.gguf"
        gguf_file.write_bytes(b"GGUF")
        with pytest.raises(UnsupportedFeatureError):
            DiskPrefix(store, gguf_file, "raw")

        gguf_dir = tmp_path / "gguf_dir"
        gguf_dir.mkdir()
        (gguf_dir / "weights.gguf").write_bytes(b"GGUF")
        with pytest.raises(UnsupportedFeatureError):
            DiskPrefix(store, gguf_dir, "raw")
    finally:
        store.close()

    # Short reads in _hash_safetensors_fast must hash identical bytes to a full read.
    shard = tmp_path / "model.safetensors"
    header = b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
    payload = b"\x01\x02\x03\x04" * 60000  # > 3 * _SAMPLE_WINDOW
    shard.write_bytes(struct.pack("<Q", len(header)) + header + payload)

    full_hasher = hashlib.sha256()
    _hash_safetensors_fast(shard, full_hasher)

    raw_bytes = shard.read_bytes()

    class _ShortReader:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            if n <= 0:
                return self._buf.read(n)
            return self._buf.read(min(n, 3))

        def seek(self, offset: int) -> int:
            return self._buf.seek(offset)

        def __enter__(self) -> _ShortReader:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    real_open = type(shard).open

    def _short_open(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == shard and mode == "rb":
            return _ShortReader(raw_bytes)
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(type(shard), "open", _short_open)
    short_hasher = hashlib.sha256()
    _hash_safetensors_fast(shard, short_hasher)
    assert short_hasher.digest() == full_hasher.digest()

    monkeypatch.undo()
    shard.write_bytes(struct.pack("<Q", len(header)) + header[:4])
    with pytest.raises(ValueError, match="invalid safetensors header length"):
        _hash_safetensors_fast(shard, hashlib.sha256())
    shard.write_bytes(raw_bytes[:4])
    with pytest.raises(ValueError, match="truncated"):
        _hash_safetensors_fast(shard, hashlib.sha256())

    # Sync write_raw after close() must be a no-op and leave stats untouched.
    src = write_tiny_gpt2(tmp_path / "model").directory
    sync_store = DiskKVStore(tmp_path / "sync_disk", max_bytes=16384)
    prefix = DiskPrefix(sync_store, src, "raw", async_writes=False)
    prefix.write_raw(b"before", b"payload")
    assert prefix.stats().writes_completed == 1
    prefix.close()
    prefix.write_raw(b"after", b"payload")
    assert prefix.stats().writes_queued == 1
    assert prefix.stats().writes_dropped == 0


@pytest.mark.unit
def test_disk_prefix_cuda_async_staging_pool_reservation_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ayaka.kvcache.disk_prefix as disk_prefix_mod

    src = write_tiny_gpt2(tmp_path / "model").directory
    store = DiskKVStore(tmp_path / "disk", max_bytes=65536)
    prefix = DiskPrefix(store, src, "raw", max_pending_writes=1, max_pending_bytes=4096)

    created_events: list[_FakeEvent] = []
    main_wait_events: list[_FakeEvent] = []
    alloc_sizes: list[int] = []
    # The writer thread waits for a copy to land before it writes; clearing this keeps it pending.
    copied = threading.Event()
    copied.set()

    class _FakeEvent:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.ready = False
            self.sync_calls = 0

        def query(self) -> bool:
            return self.ready

        def synchronize(self) -> None:
            assert copied.wait(timeout=30)
            self.sync_calls += 1
            self.ready = True

    copy_calls = 0

    class _FakeStream:
        def __init__(self, is_main: bool = False) -> None:
            self.is_main = is_main
            self.sync_calls = 0
            self._last_copy_calls = 0

        def wait_stream(self, other: Any) -> None:
            pass

        def wait_event(self, ev: _FakeEvent) -> None:
            if self.is_main:
                main_wait_events.append(ev)

        def record_event(self) -> _FakeEvent:
            kind = "d2h" if copy_calls > self._last_copy_calls else "d2d"
            self._last_copy_calls = copy_calls
            ev = _FakeEvent(kind)
            created_events.append(ev)
            return ev

        def synchronize(self) -> None:
            self.sync_calls += 1

    main_stream = _FakeStream(is_main=True)
    d2h_stream = _FakeStream(is_main=False)

    class _FakeStreamCtx:
        def __init__(self, stream: Any) -> None:
            self._stream = stream

        def __enter__(self) -> _FakeStreamCtx:
            return self

        def __exit__(self, *args: object) -> None:
            pass

    class _FakeCUDA:
        @staticmethod
        def Stream(device: Any = None) -> _FakeStream:  # noqa: N802
            return d2h_stream

        @staticmethod
        def current_stream(device: Any = None) -> _FakeStream:
            return main_stream

        @staticmethod
        def stream(stream: Any) -> _FakeStreamCtx:
            return _FakeStreamCtx(stream)

    class _FakeStagedTensor:
        def __init__(self, nbytes: int) -> None:
            self._buf = torch.zeros(nbytes, dtype=torch.uint8)

        def numel(self) -> int:
            return int(self._buf.numel())

        def element_size(self) -> int:
            return 1

        def numpy(self) -> Any:
            return self._buf.numpy()

        def __getitem__(self, key: slice) -> _FakeStagedSlice:
            return _FakeStagedSlice(self._buf[key])

    fail_copy = False

    class _FakeStagedSlice:
        def __init__(self, view: Any) -> None:
            self._view = view

        def copy_(self, src_t: Any, non_blocking: bool = False) -> None:
            nonlocal copy_calls
            if fail_copy:
                raise RuntimeError("simulated copy failure")
            copy_calls += 1
            self._view.copy_(src_t._tensor)

    class _FakeCUDATensor:
        def __init__(self, data: Any) -> None:
            self._tensor = data
            self.device = type("_Dev", (), {"type": "cuda", "index": 0})()

        def numel(self) -> int:
            return int(self._tensor.numel())

        def element_size(self) -> int:
            return int(self._tensor.element_size())

        def detach(self) -> _FakeCUDATensor:
            return self

        def contiguous(self) -> _FakeCUDATensor:
            return _FakeCUDATensor(self._tensor.clone())

        def clone(self) -> _FakeCUDATensor:
            return _FakeCUDATensor(self._tensor.clone())

        def data_ptr(self) -> int:
            return int(self._tensor.data_ptr())

        def record_stream(self, stream: Any) -> None:
            pass

        def view(self, dtype: Any) -> _FakeCUDATensor:
            return _FakeCUDATensor(self._tensor.view(dtype))

        def reshape(self, *shape: int) -> _FakeCUDATensor:
            return _FakeCUDATensor(self._tensor.reshape(*shape))

    class _FakeTorch:
        uint8 = torch.uint8
        cuda = _FakeCUDA()

        @staticmethod
        def empty(size: int, *, dtype: Any = None, pin_memory: bool = False) -> _FakeStagedTensor:
            alloc_sizes.append(size)
            return _FakeStagedTensor(size)

    monkeypatch.setattr(disk_prefix_mod, "require_torch", lambda capability="": _FakeTorch)
    try:
        blk = (
            _FakeCUDATensor(torch.ones(16, dtype=torch.float32)),
            _FakeCUDATensor(torch.ones(16, dtype=torch.float32)),
        )
        # 1. Invalid tenant fails before allocating staging buffer or launching D2H.
        with pytest.raises(ValueError, match="quota identity"):
            prefix.write(b"bad-tenant", blk, tenant=b"short")  # type: ignore[arg-type]
        assert alloc_sizes == []
        assert created_events == []

        # 2. Failed D2H synchronizes D2H stream and rolls back reservation without leaking.
        fail_copy = True
        with pytest.raises(RuntimeError, match="simulated copy failure"):
            prefix.write(b"fail-d2h", blk)  # type: ignore[arg-type]
        fail_copy = False
        assert d2h_stream.sync_calls == 1
        assert prefix.stats().pending_writes == 0
        assert prefix.stats().pending_bytes == 0
        # Buffer from failed write was returned to pool after sync -> next write reuses it.
        assert len(alloc_sizes) == 1

        # 3. Normal write reuses pooled buffer, main stream only waits on d2d_event (not d2h_event).
        main_wait_events.clear()
        created_events.clear()
        copied.clear()
        prefix.write(b"k1", blk)  # type: ignore[arg-type]
        assert len(alloc_sizes) == 1  # reused from pool!
        assert [ev.kind for ev in main_wait_events] == ["d2d"]
        assert any(ev.kind == "d2h" for ev in created_events)

        # 4. Pending limit drops second write BEFORE allocating another buffer or launching D2H.
        before_events = len(created_events)
        prefix.write(b"k2", blk)  # type: ignore[arg-type]
        assert len(alloc_sizes) == 1
        assert len(created_events) == before_events
        assert prefix.stats().writes_dropped == 1

        copied.set()
        prefix.flush()
        assert prefix.stats().writes_completed == 1
        assert prefix.read(b"k1") is not None

        # 5. Subsequent write reuses pooled staging buffer once its event finished.
        prefix.write(b"k3", blk)  # type: ignore[arg-type]
        prefix.flush()
        assert len(alloc_sizes) == 1
        assert prefix.stats().writes_completed == 2
    finally:
        copied.set()
        prefix.close()


@pytest.mark.unit
def test_build_engine_closes_disk_and_host_store_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ayaka.engine.build as build_mod

    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=7)
    directory = tmp_path / "disk"
    cfg = replace(
        tiny_engine_config(src, block_size=4, num_blocks=33, max_running=1),
        host_memory=HostMemoryConfig(
            enabled=True,
            max_host_kv_mb=4,
            pinned=False,
            allow_pageable=True,
            host_codec="raw",
            disk_kv_dir=str(directory),
            disk_kv_max_mb=4,
        ),
    )

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("injected build failure")

    monkeypatch.setattr(build_mod, "tokenizer_service", _boom)
    with pytest.raises(RuntimeError, match="injected build failure"):
        build_engine(cfg, tokenizer=tiny_tokenizer())

    # If DiskPrefix/DiskKVStore were not closed, acquiring exclusive=True raises EWOULDBLOCK.
    probe_store = DiskKVStore(directory, max_bytes=4 * 1024 * 1024, exclusive=True)
    probe_store.close()


@pytest.mark.unit
def test_disk_prefix_identity_ignores_chunk_tokens_for_dense_models(tmp_path: Path) -> None:
    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=7)
    directory = tmp_path / "disk"
    cfg_small_chunk = replace(
        tiny_engine_config(src, block_size=4, num_blocks=33, max_running=1),
        scheduler=SchedulerConfig(max_tokens_per_step=128),
        host_memory=HostMemoryConfig(disk_kv_dir=str(directory), disk_kv_max_mb=4),
    )
    cfg_large_chunk = replace(
        cfg_small_chunk,
        scheduler=SchedulerConfig(max_tokens_per_step=256),
    )
    prompt = "a" * 64
    engine = build_engine(cfg_small_chunk, tokenizer=tiny_tokenizer())
    try:
        cold, expected = _generate(engine, prompt)
        assert cold == 0
        assert engine.kv.disk_prefix is not None
        engine.kv.disk_prefix.flush()
    finally:
        engine.shutdown()

    # Different chunk_tokens on the same dense model must still hit disk prefixes.
    engine = build_engine(cfg_large_chunk, tokenizer=tiny_tokenizer())
    try:
        assert _generate(engine, prompt) == (64, expected)
    finally:
        engine.shutdown()

    plan_small = plan_engine(cfg_small_chunk)
    plan_large = plan_engine(cfg_large_chunk)
    assert isinstance(plan_small.group, KVGroup)
    assert _disk_prefix_identity(cfg_small_chunk, plan_small, plan_small.group) == (
        _disk_prefix_identity(cfg_large_chunk, plan_large, plan_small.group)
    )

    moe_cfg = ModelConfig(
        architecture="Qwen3MoeForCausalLM",
        vocab_size=32,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_act="silu",
        norm_eps=1e-6,
        tie_word_embeddings=False,
        num_experts=4,
        experts_per_token=2,
        moe_intermediate_size=16,
    )
    assert moe_cfg.is_moe
    moe_plan_a = replace(plan_small, model_config=moe_cfg, chunk_tokens=128)
    moe_plan_b = replace(plan_small, model_config=moe_cfg, chunk_tokens=256)
    assert _disk_prefix_identity(cfg_small_chunk, moe_plan_a, plan_small.group) != (
        _disk_prefix_identity(cfg_large_chunk, moe_plan_b, plan_small.group)
    )


@pytest.mark.unit
def test_promote_plain_runs_protects_ram_digests_and_rolls_back_register(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = KVSpec(
        num_layers=1,
        num_kv_heads=2,
        head_dim=4,
        block_size=4,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    group = KVGroup(layer_ids=(0,), spec=spec)
    pools = [KVPool(group, 4, device="cpu")]  # 3 usable blocks
    host = HostKVStore([group], capacity_blocks=2, pinned=False, allow_pageable=True)
    root = ChainRoot(model_id="tiny", dtype="fp32", codec="raw", block_size=4)
    kv = KVCacheManager(
        [group],
        [4],
        max_requests=4,
        max_blocks_per_request=4,
        prefix=HashPrefixCache(root),
        host_store=host,
        pools=pools,
    )
    try:
        tokens_a = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        tokens_b = [11, 12, 13, 14, 15, 16, 17, 18, 19]
        assert kv.allocate(
            RequestId("a"), len(tokens_a), kv.match_and_promote_prefix(tokens_a, None)
        )
        kv.commit(RequestId("a"), len(tokens_a))
        kv.cache_blocks(RequestId("a"), tokens_a[:8])
        kv.free(RequestId("a"))

        assert kv.allocate(
            RequestId("b"), len(tokens_b), kv.match_and_promote_prefix(tokens_b, None)
        )
        kv.commit(RequestId("b"), len(tokens_b))
        kv.cache_blocks(RequestId("b"), tokens_b[:8])
        kv.free(RequestId("b"))
        host.flush()

        # Host RAM is full (2/2) with A0, A1 while VRAM holds B0, B1.
        # Promoting A allocates 2 blocks (evicting B0, B1), which must NOT evict queued A0, A1.
        promoted = kv.match_and_promote_prefix(tokens_a, None)
        assert promoted is not None
        assert promoted.num_blocks == 2
        kv.check_integrity()
    finally:
        host.close()

    # Multi-group registration failure must roll back partial matched appends cleanly.
    g0 = KVGroup(layer_ids=(0,), spec=spec)
    g1 = KVGroup(layer_ids=(1,), spec=spec)
    multi_pools = [KVPool(g0, 5, device="cpu"), KVPool(g1, 5, device="cpu")]
    multi_host = HostKVStore([g0, g1], capacity_blocks=4, pinned=False, allow_pageable=True)
    multi_kv = KVCacheManager(
        [g0, g1],
        [5, 5],
        max_requests=4,
        max_blocks_per_request=4,
        prefix=HashPrefixCache(root),
        host_store=multi_host,
        pools=multi_pools,
    )
    try:
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert multi_kv.allocate(
            RequestId("seed"), len(tokens), multi_kv.match_prefix(tokens, None)
        )
        multi_kv.commit(RequestId("seed"), len(tokens))
        multi_kv.cache_blocks(RequestId("seed"), tokens[:8])
        multi_kv.free(RequestId("seed"))

        # Evict everything to host RAM, then pre-register digest 0 only in group 1 so
        # group 0 registers and group 1 fails during batch promotion.
        other = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45]
        assert multi_kv.allocate(RequestId("evict"), len(other), multi_kv.match_prefix(other, None))
        multi_kv.commit(RequestId("evict"), len(other))
        multi_kv.free(RequestId("evict"))
        multi_host.flush()

        # Simulate group 1 failing pool.register() after group 0 appended to matched[0].
        monkeypatch.setattr(multi_kv._pools[1], "register", lambda _bid, _d: False)

        res = multi_kv.match_and_promote_prefix(tokens, None)
        assert res is not None
        assert res.num_blocks == 0
        assert len(res.blocks[0]) == len(res.blocks[1]) == 0
        multi_kv.check_integrity()
    finally:
        multi_host.close()


@pytest.mark.unit
def test_engine_core_cycle_overlap_records_prefill_rate(tmp_path: Path) -> None:
    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=7)
    directory = tmp_path / "disk"
    cfg = replace(
        tiny_engine_config(
            src,
            block_size=4,
            num_blocks=33,
            max_running=2,
            max_tokens_per_step=128,
            max_in_flight=2,
        ),
        host_memory=HostMemoryConfig(disk_kv_dir=str(directory), disk_kv_max_mb=4),
    )
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        disk = engine.kv.disk_prefix
        assert disk is not None
        assert disk.stats().ewma_prefill_tok_per_sec is None
        cold, _ = _generate(engine, "a" * 64)
        assert cold == 0
        assert disk.stats().ewma_prefill_tok_per_sec is not None
    finally:
        engine.shutdown()


@pytest.mark.unit
def test_the_prefill_rate_covers_the_chunks_that_do_not_wait_for_the_gpu(tmp_path: Path) -> None:
    # Only the last chunk of a prompt samples, so only its step waits for the device. Timing the
    # others on their own made a prefill look so fast that no long prefix was ever restored.
    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=7)
    cfg = replace(
        tiny_engine_config(src, block_size=4, num_blocks=65, max_tokens_per_step=32),
        host_memory=HostMemoryConfig(disk_kv_dir=str(tmp_path / "disk"), disk_kv_max_mb=4),
    )
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        disk = engine.kv.disk_prefix
        assert disk is not None
        recorded: list[tuple[int, float]] = []
        disk.record_prefill_rate = lambda rows, seconds: recorded.append((rows, seconds))  # type: ignore[method-assign]
        ticks = iter(range(10_000))
        engine._clock = lambda: float(next(ticks))
        _generate(engine, "a" * 100)
    finally:
        engine.shutdown()

    [(rows, seconds)] = recorded
    assert rows == 101  # the start token and 100 characters: four chunks, one rate
    assert seconds > 4  # from the start of the first chunk to the end of the last


@pytest.mark.unit
@pytest.mark.parametrize(("whole_chunks", "expected"), [(True, 0), (False, 16)])
def test_sealkv_partial_sink_respects_prefill_shape(whole_chunks: bool, expected: int) -> None:
    kv, mgr = _small_sealkv_cache(chunk_tokens=32, whole_chunks=whole_chunks)
    prompt = list(range(33))
    rid = RequestId("seed")
    mgr.register_pending(rid, prompt)
    assert kv.allocate(rid, 33, kv.match_prefix(prompt, None))
    kv.commit(rid, 33)
    mgr.seal_eligible(rid, computed_tokens=33)
    assert kv.cache_blocks(rid, prompt[:32]) == 2
    kv.free(rid)
    mgr.release(rid)
    partial = [*prompt[:16], 99, *prompt[17:]]
    for tokens, count in ((partial, expected), (prompt, 32)):
        match = kv.match_and_promote_prefix(tokens, None)
        assert match is not None
        assert match.num_tokens == count
        assert kv.cached_prefix_blocks(tokens) == count // 16
        assert len(match.blocks[0]) == count // 16
    kv.check_integrity()


def _small_sealkv_cache(
    *, chunk_tokens: int, whole_chunks: bool = False
) -> tuple[KVCacheManager, SealKVSessionManager]:
    from ayaka.core.types import KVLayoutKind
    from ayaka.kvcache.sealkv import SealKVPool, SealKVSpec
    from ayaka.kvcache.storage.spec import KVGroup, KVSpec

    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        dtype=DType.FP16,
        codec="sealkv_k4v2",
        sink_blocks=2,
        window_blocks=2,
    )
    # Only 4 usable physical raw blocks (IDs 1..4), while logical pool has 16 blocks.
    pool = SealKVPool(spec, num_raw_blocks=5, num_sealed_blocks=8, device="cpu")
    mgr = SealKVSessionManager(
        pool,
        model_id="m",
        enable_prefix_cache=True,
        moe_chunk_tokens=chunk_tokens if whole_chunks else 0,
    )
    group = KVGroup(
        layer_ids=(0,),
        spec=KVSpec(
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            dtype=DType.FP16,
            block_size=16,
            layout=KVLayoutKind.NHD,
            codec="sealkv_k4v2",
        ),
    )
    kv = KVCacheManager([group], [16], max_requests=4, max_blocks_per_request=8)
    kv.attach_sealkv(mgr, chunk_tokens=chunk_tokens, whole_chunks=whole_chunks)
    return kv, mgr


@pytest.mark.unit
def test_sealkv_multi_request_raw_exhaustion_and_pin_prefix() -> None:
    kv, mgr = _small_sealkv_cache(chunk_tokens=64)

    # 1. Populate and pin a 2-block (32-token) sink prefix.
    p1 = list(range(1, 34))
    mgr.register_pending("r1", p1)
    assert kv.allocate(RequestId("r1"), 33, kv.match_prefix(p1, None))
    kv.commit(RequestId("r1"), 33)
    mgr.seal_eligible("r1", computed_tokens=33)
    assert kv.cache_blocks(RequestId("r1"), p1[:32]) == 2
    kv.free(RequestId("r1"))
    mgr.release("r1")

    assert kv.pin_prefix(p1) == 2
    # Allocate a different request consuming the remaining 2 free raw blocks (32 tokens).
    p2 = list(range(100, 149))
    mgr.register_pending("r2", p2)
    assert kv.allocate(RequestId("r2"), 32, kv.match_prefix(p2, None))
    kv.commit(RequestId("r2"), 32)
    # Pinned sink blocks must survive; r2 cannot grow by another block while raw pool is full.
    assert not kv.allocate(RequestId("r2"), 16)
    # A third request must receive False (not crash with CapacityError).
    p3 = list(range(200, 233))
    mgr.register_pending("r3", p3)
    assert not kv.allocate(RequestId("r3"), 16, kv.match_prefix(p3, None))
    assert not mgr.has_request("r3") or "r3" in mgr._pending
    kv.check_integrity()

    # After unpinning p1 and freeing r2, p1's sink blocks were still resident and r3 can now run.
    assert kv.cached_prefix_blocks(p1) == 2
    assert kv.unpin_prefix(p1) == 2
    kv.free(RequestId("r2"))
    mgr.release("r2")
    assert kv.allocate(RequestId("r3"), 32, kv.match_prefix(p3, None))
    kv.free(RequestId("r3"))
    mgr.release("r3")
    assert mgr.stats().raw_used_blocks == 0
    kv.check_integrity()


@pytest.mark.gpu
@pytest.mark.parametrize("length", [192, 512])
def test_sealkv_graph_prefix_restart(
    tmp_path: Path, length: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = tiny_config(
        vocab_size=300,
        max_position_embeddings=1024,
        hidden_size=128,
        intermediate_size=512,
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=64,
    )
    src = write_checkpoint(tmp_path / "model", tiny_gpt2_state(cfg, seed=7), cfg)
    base = tiny_engine_config(
        src, num_blocks=65, block_size=16, max_running=1, max_tokens_per_step=128
    )
    config = replace(
        base,
        device=DeviceConfig(device="cuda", dtype=DType.FP16, cuda_graph=True),
        cache=replace(base.cache, kv_dtype="sealkv_k4v2", prefix_cache=True),
        host_memory=HostMemoryConfig(
            enabled=length == 192,
            max_host_kv_mb=4,
            host_codec="raw",
            disk_kv_dir=str(tmp_path / "disk"),
            disk_kv_max_mb=16,
            disk_kv_tenant_max_mb=12,
            disk_kv_fsync=True,
        ),
    )
    rng = torch.Generator().manual_seed(1987)
    prompt = "".join(chr(t) for t in torch.randint(32, 126, (length,), generator=rng).tolist())
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        mgr = engine.runner.sealkv_manager
        assert mgr is not None
        events: list[str] = []
        seal = mgr.seal_eligible
        readback = engine.runner._readback
        staged = readback.staged

        def trace_seal(request_id: str, *, computed_tokens: int | None = None) -> int:
            count = seal(request_id, computed_tokens=computed_tokens)
            events.append("seal")
            return count

        def trace_staged() -> None:
            staged()
            events.append("fence")

        with monkeypatch.context() as patch:
            patch.setattr(mgr, "seal_eligible", trace_seal)
            patch.setattr(readback, "staged", trace_staged)
            cold, ids = _generate(engine, prompt)
        # The first chunk samples nothing, so no readback protects its pinned inputs: the step
        # fences them itself, right after the copies and before its compute (and seal) is queued.
        assert events[:2] == ["fence", "seal"]
        assert cold == 0
        # Full append-only SealKV snapshot restores the entire committed prefix (192 or 512).
        assert _generate(engine, prompt) == (length, ids)
        assert _generate(engine, prompt, cache=False) == (0, ids)
        assert mgr.stats().prefix_sink_hits == 8
        assert mgr.stats().prefix_sealed_hits == (8 if length == 512 else 0)
        graph = engine.runner.graph
        assert graph is not None
        assert graph.replays > 0
        if length == 512:
            # Partial edit inside the sink/middle must fall back cleanly to aligned sink (64).
            suffix = "!" if prompt[63] != "!" else "?"
            changed = prompt[:63] + suffix + prompt[64:]
            _, reference = _generate(engine, changed, cache=False)
            assert _generate(engine, changed) == (64, reference)
    finally:
        engine.shutdown()

    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        assert _generate(engine, prompt) == (length, ids)
        disk = engine.kv.disk_prefix
        assert disk is not None
        assert disk.store.stats().hits >= (length // 16)
        assert _generate(engine, prompt, salt="different") == (0, ids)
        if length == 192:
            host = engine.kv.host_store
            assert host is not None
            # Evict all 12 physical raw blocks (8 sink + 4 window) into Host RAM.
            for letter in "abcd":
                _generate(engine, letter * length)
            host.flush()
            assert host.stats().offloads >= 12
            hits = disk.store.stats().hits
            assert _generate(engine, prompt) == (192, ids)
            assert host.stats().promotions >= 12
            assert disk.store.stats().hits == hits
        engine.add_request(
            GenerateRequest(
                request_id=RequestId("abort"),
                prompt=prompt,
                cache_salt="tenant",
                sampling=SamplingParams(temperature=0.0, max_tokens=6),
            ),
            stream=True,
        )
        engine.step()
        assert engine.abort(RequestId("abort"))
        while engine.has_unfinished:
            engine.step()
        mgr = engine.runner.sealkv_manager
        assert mgr is not None
        assert not mgr.has_request("abort")
        assert mgr.stats().raw_used_blocks == mgr.stats().sealed_used_blocks == 0
        engine.kv.check_integrity()
    finally:
        engine.shutdown()


@pytest.mark.gpu
def test_sealkv_snapshot_mid_block_and_manifest_corruption_fallback(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = tiny_config(
        vocab_size=300,
        max_position_embeddings=1024,
        hidden_size=128,
        intermediate_size=512,
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=64,
    )
    src = write_checkpoint(tmp_path / "model", tiny_gpt2_state(cfg, seed=11), cfg)
    disk_dir = tmp_path / "disk"
    base = tiny_engine_config(
        src, num_blocks=65, block_size=16, max_running=1, max_tokens_per_step=128
    )
    config = replace(
        base,
        device=DeviceConfig(device="cuda", dtype=DType.FP16, cuda_graph=True),
        cache=replace(base.cache, kv_dtype="sealkv_k4v2", prefix_cache=True),
        host_memory=HostMemoryConfig(
            enabled=False,
            disk_kv_dir=str(disk_dir),
            disk_kv_max_mb=16,
        ),
    )
    rng = torch.Generator().manual_seed(2026)
    prompt = "".join(chr(t) for t in torch.randint(32, 126, (512,), generator=rng).tolist())

    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        cold, ids = _generate(engine, prompt)
        assert cold == 0
        assert _generate(engine, prompt) == (512, ids)
    finally:
        engine.shutdown()

    # Locate the AYSNAP01 manifest and one sealed middle block on SSD.
    import struct

    manifest_path: Path | None = None
    non_manifest: list[tuple[int, Path]] = []
    for path in sorted(disk_dir.glob("kv_*.ayk")):
        raw = path.read_bytes()
        if b"AYSNAP01" in raw[:64]:
            manifest_path = path
        else:
            payload_len = struct.unpack_from("<Q", raw, 16)[0]
            non_manifest.append((payload_len, path))
    assert manifest_path is not None
    assert non_manifest
    # Sealed K4V2 blocks have strictly smaller payloads than raw FP16 sink/window blocks.
    non_manifest.sort(key=lambda item: item[0])
    smallest_len, sealed_path = non_manifest[0]
    largest_len = non_manifest[-1][0]
    assert smallest_len < largest_len

    # 1. Corrupt one sealed middle block -> atomically reject snapshot & fall back to Sink (128).
    corrupted = bytearray(sealed_path.read_bytes())
    corrupted[24] ^= 0xFF
    sealed_path.write_bytes(corrupted)

    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        cached, got = _generate(engine, prompt)
        assert cached == 128
        assert got == ids
    finally:
        engine.shutdown()

    # 2. Corrupt the manifest itself -> still fall back cleanly to Sink (128) with exact output.
    assert manifest_path.exists()
    bad_manifest = bytearray(manifest_path.read_bytes())
    bad_manifest[24] ^= 0xFF
    manifest_path.write_bytes(bad_manifest)

    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        cached, got = _generate(engine, prompt)
        assert cached == 128
        assert got == ids
    finally:
        engine.shutdown()


@pytest.mark.unit
def test_sealkv_promotes_evicted_sink_data_from_host() -> None:
    from ayaka.kvcache.host_store import HostKVStore

    kv, mgr = _small_sealkv_cache(chunk_tokens=64)
    from ayaka.kvcache.storage.spec import KVGroup

    group = kv.groups[0]
    assert isinstance(group, KVGroup)
    raw = mgr.pool.raw_pool_view(group)
    host = HostKVStore([raw.group], capacity_blocks=8, pinned=False, allow_pageable=True)
    kv.attach_storage([raw], host)
    try:
        tokens = list(range(33))
        rid = RequestId("original")
        mgr.register_pending(rid, tokens)
        assert kv.allocate(rid, len(tokens), kv.match_prefix(tokens, None))
        kv.commit(rid, len(tokens))
        for i, bid in enumerate(mgr._requests[rid].signed_blocks):
            key, value = mgr.pool.raw_block_tensors(bid)
            key.fill_(i + 1)
            value.fill_(i + 11)
        mgr.seal_eligible(rid, computed_tokens=len(tokens))
        assert kv.cache_blocks(rid, tokens[:32]) == 2
        kv.free(rid)
        mgr.release(rid)

        other = RequestId("evict")
        prompt = list(range(100, 164))
        mgr.register_pending(other, prompt)
        assert kv.allocate(other, 64, kv.match_prefix(prompt, None))
        host.flush()
        for bid in mgr._requests[other].signed_blocks:
            for tensor in mgr.pool.raw_block_tensors(bid):
                tensor.zero_()
        kv.free(other)
        mgr.release(other)
        assert kv.cached_prefix_blocks(tokens) == 0
        match = kv.match_and_promote_prefix(tokens, None)
        assert match is not None
        assert match.num_blocks == 2
        restored = RequestId("restored")
        mgr.register_pending(restored, tokens)
        assert kv.allocate(restored, 1, match)
        for i, bid in enumerate(mgr._requests[restored].signed_blocks[:2]):
            key, value = mgr.pool.raw_block_tensors(bid)
            assert torch.all(key == i + 1)
            assert torch.all(value == i + 11)
        kv.free(restored)
        mgr.release(restored)
        kv.check_integrity()
    finally:
        host.close()


@pytest.mark.unit
def test_sealkv_concurrent_known_requests_reserve_raw_and_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv, mgr = _small_sealkv_cache(chunk_tokens=64)
    p1 = list(range(1, 65))
    p2 = list(range(100, 165))
    r1 = RequestId("r1")
    r2 = RequestId("r2")

    mgr.register_pending(r1, p1)
    assert kv.allocate(r1, 32, kv.match_prefix(p1, None))
    kv.commit(r1, 32)

    mgr.register_pending(r2, p2)
    assert kv.allocate(r2, 16, kv.match_prefix(p2, None))
    kv.commit(r2, 16)

    # 3 of 4 usable physical raw blocks are held; only 1 free physical block remains.
    assert mgr.stats().raw_free_blocks == 1

    # Both requests are now known=True. r1's extension MUST reserve the 1 remaining
    # physical raw block immediately so r2 cannot overcommit or collide on it.
    assert kv.allocate(r1, 16)
    assert mgr.stats().raw_free_blocks == 0
    assert len(mgr._requests[r1].signed_blocks) == 3
    assert not kv.allocate(r2, 16)
    assert len(mgr._requests[r2].signed_blocks) == 1
    assert set(mgr._requests[r1].signed_blocks).isdisjoint(mgr._requests[r2].signed_blocks)

    # Free r2 -> 1 physical raw block returns. Extending r1 by 2 blocks fails cleanly.
    kv.free(r2)
    mgr.release(r2)
    kv.commit(r1, 16)
    assert mgr.stats().raw_free_blocks == 1
    assert not kv.allocate(r1, 32)
    assert mgr.stats().raw_free_blocks == 1
    assert len(mgr._requests[r1].signed_blocks) == 3

    # If logical allocation fails after reserve_raw(), raw blocks must roll back cleanly.
    def _boom() -> int:
        raise RuntimeError("injected logical pool failure")

    monkeypatch.setattr(kv._pools[0], "allocate", _boom)
    with pytest.raises(RuntimeError, match="injected logical pool failure"):
        kv.allocate(r1, 16)
    assert mgr.stats().raw_free_blocks == 1
    assert len(mgr._requests[r1].signed_blocks) == 3
    kv.free(r1)
    mgr.release(r1)
    assert mgr.stats().raw_used_blocks == 0
    kv.check_integrity()


@pytest.mark.unit
def test_sealkv_promote_sink_touches_resident_blocks_before_allocating() -> None:
    kv, mgr = _small_sealkv_cache(chunk_tokens=64)
    group = kv.groups[0]
    assert isinstance(group, KVGroup)
    raw = mgr.pool.raw_pool_view(group)
    host = HostKVStore([raw.group], capacity_blocks=8, pinned=False, allow_pageable=True)
    kv.attach_storage([raw], host)
    try:
        tokens = list(range(33))
        rid = RequestId("seed")
        mgr.register_pending(rid, tokens)
        assert kv.allocate(rid, len(tokens), kv.match_prefix(tokens, None))
        kv.commit(rid, len(tokens))
        for i, bid in enumerate(mgr._requests[rid].signed_blocks[:2]):
            key, value = mgr.pool.raw_block_tensors(bid)
            key.fill_(i + 10)
            value.fill_(i + 20)
        mgr.seal_eligible(rid, computed_tokens=len(tokens))
        assert kv.cache_blocks(rid, tokens[:32]) == 2
        kv.free(rid)
        mgr.release(rid)

        assert mgr.prefix_cache is not None
        digests = mgr.prefix_cache.digests(mgr.prefix_cache.root(None), tokens)
        d0, d1 = digests[0], digests[1]
        b1 = mgr._raw_blocks.lookup(d1)
        assert b1 is not None

        # Pin/touch d1 in _raw_blocks while evicting d0 to Host RAM.
        mgr._raw_blocks.touch(b1)
        other = RequestId("evict-d0")
        p_evict = list(range(100, 148))
        mgr.register_pending(other, p_evict)
        assert kv.allocate(other, 48, kv.match_prefix(p_evict, None))
        host.flush()
        kv.free(other)
        mgr.release(other)
        mgr._raw_blocks.free(b1)
        assert mgr._raw_blocks.lookup(d0) is None
        assert mgr._raw_blocks.lookup(d1) == b1

        # Put another cached block behind b1 in the free queue, then consume the leading
        # uncached blocks so b1 sits at the exact head of _raw_blocks.free_queue().
        tail_req = RequestId("tail")
        p_tail = list(range(500, 517))
        mgr.register_pending(tail_req, p_tail)
        assert kv.allocate(tail_req, len(p_tail), kv.match_prefix(p_tail, None))
        kv.commit(tail_req, len(p_tail))
        mgr.seal_eligible(tail_req, computed_tokens=len(p_tail))
        kv.free(tail_req)
        mgr.release(tail_req)

        holder = RequestId("holder")
        p_hold = list(range(600, 632))
        mgr.register_pending(holder, p_hold)
        assert kv.allocate(holder, 32, kv.match_prefix(p_hold, None))
        assert mgr._raw_blocks.free_queue()[0] == b1

        # Zero b1's non-resident sibling to be certain d0 comes from Host RAM and b1 stays.
        assert mgr.promote_sink(None, digests)[0] == 2
        restored_b0 = mgr._raw_blocks.lookup(d0)
        assert restored_b0 is not None
        assert mgr._raw_blocks.lookup(d1) == b1
        k0, v0 = mgr.pool.raw_block_tensors(restored_b0)
        k1, v1 = mgr.pool.raw_block_tensors(b1)
        assert torch.all(k0 == 10)
        assert torch.all(v0 == 20)
        assert torch.all(k1 == 11)
        assert torch.all(v1 == 21)

        kv.free(holder)
        mgr.release(holder)

        # Also verify when b1 is the ONLY free block: promote_sink must NOT evict b1.
        mgr._raw_blocks.touch(b1)
        evict_again = RequestId("evict-again")
        mgr.register_pending(evict_again, p_evict)
        assert kv.allocate(evict_again, 48, kv.match_prefix(p_evict, None))
        mgr._raw_blocks.free(b1)
        assert mgr._raw_blocks.free_queue() == [b1]
        assert mgr.promote_sink(None, digests)[0] == 0
        assert mgr._raw_blocks.lookup(d1) == b1
        kv.free(evict_again)
        mgr.release(evict_again)
        kv.check_integrity()
    finally:
        host.close()


@pytest.mark.unit
def test_moe_grant_chunk_shrink_aligns_chunk_keys() -> None:
    kv, mgr = _small_sealkv_cache(chunk_tokens=32, whole_chunks=True)
    assert mgr.prefix_cache is not None

    # Occupy 3 of 4 raw blocks so a 32-token MoE chunk must shrink to 16 tokens.
    filler_tokens = list(range(500, 548))
    filler = RequestId("filler")
    mgr.register_pending(filler, filler_tokens)
    assert kv.allocate(filler, 48, kv.match_prefix(filler_tokens, None))

    prompt = list(range(64))
    req1 = Request(
        request_id=RequestId("r1"), prompt=tuple(prompt), params=SamplingParams(), arrival=0.0
    )
    mgr.register_pending(req1.request_id, prompt)
    match1 = kv.match_and_promote_prefix(prompt, None)
    assert match1 is not None
    assert match1.num_blocks == 0

    granted1 = grant_chunk(kv, req1, 32, match1)
    assert granted1 == 16
    kv.commit(req1.request_id, 16)
    req1.computed = 16
    mgr.seal_eligible(req1.request_id, computed_tokens=16)
    assert kv.cache_blocks(req1.request_id, prompt[:16]) == 1

    # Free filler so r1 can finish its second chunk [16:48].
    kv.free(filler)
    mgr.release(filler)
    granted2 = grant_chunk(kv, req1, 32)
    assert granted2 == 32
    kv.commit(req1.request_id, 32)
    req1.computed = 48
    mgr.seal_eligible(req1.request_id, computed_tokens=48)
    assert kv.cache_blocks(req1.request_id, prompt[16:48]) == 1

    # Both logical pool and SealKV raw pool must agree on the shrunk-chunk digests,
    # and they must NOT match the unshrunk 32-token MoE chunk digests.
    unshrunk_digests = mgr.prefix_cache.digests(mgr.prefix_cache.root(None), prompt)
    r1_chain = kv.chain_digests(req1.request_id)
    assert len(r1_chain) >= 2
    assert r1_chain[0] != unshrunk_digests[0]
    assert r1_chain[1] != unshrunk_digests[1]
    assert kv._pools[0].lookup(r1_chain[0]) is not None
    assert mgr._raw_blocks.lookup(r1_chain[0]) is not None
    assert kv._pools[0].lookup(r1_chain[1]) is not None
    assert mgr._raw_blocks.lookup(r1_chain[1]) is not None

    kv.free(req1.request_id)
    mgr.release(req1.request_id)

    # A fresh request executing unshrunk 32-token chunks must NOT falsely hit r1's
    # shrunk-chunk KV, and once it executes [0:32] cleanly, a third request DOES hit.
    req2 = Request(
        request_id=RequestId("r2"), prompt=tuple(prompt), params=SamplingParams(), arrival=0.0
    )
    mgr.register_pending(req2.request_id, prompt)
    match2 = kv.match_and_promote_prefix(prompt, None)
    assert match2 is not None
    assert match2.num_blocks == 0
    assert grant_chunk(kv, req2, 32, match2) == 32
    kv.commit(req2.request_id, 32)
    mgr.seal_eligible(req2.request_id, computed_tokens=32)
    assert kv.cache_blocks(req2.request_id, prompt[:32]) == 2
    kv.free(req2.request_id)
    mgr.release(req2.request_id)

    match3 = kv.match_and_promote_prefix(prompt, None)
    assert match3 is not None
    assert match3.num_blocks == 2
    assert match3.num_tokens == 32
    kv.check_integrity()


def _evict_block(pool: Any, target_id: int) -> None:
    """Evict ``target_id`` via ``allocate()`` (firing its eviction hook) only."""
    held = [bid for bid in pool.free_queue() if bid != target_id]
    for bid in held:
        pool.touch(bid)
    try:
        popped = pool.allocate()
        assert popped == target_id
        pool.free(popped)
    finally:
        pool.free_chain(held)


@pytest.mark.unit
def test_sealkv_snapshot_3pass_no_self_eviction_and_overlapping_window(tmp_path: Path) -> None:
    from ayaka.kvcache.sealkv import SealKVPool, SealKVSpec
    from ayaka.kvcache.sealkv_manager import _mid_key, _win_key

    src = write_tiny_gpt2(tmp_path / "model").directory
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        dtype=DType.FP16,
        codec="sealkv_k4v2",
        sink_blocks=2,
        window_blocks=2,
    )
    # Raw pool: 6 usable slots (1..6) so a 6-block chunk can run before sealing frees slots.
    pool = SealKVPool(spec, num_raw_blocks=7, num_sealed_blocks=8, device="cpu")
    mgr = SealKVSessionManager(pool, model_id="m", enable_prefix_cache=True)
    group = KVGroup(
        layer_ids=(0,),
        spec=KVSpec(
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            dtype=DType.FP16,
            block_size=16,
            layout=KVLayoutKind.NHD,
            codec="sealkv_k4v2",
        ),
    )
    kv = KVCacheManager([group], [16], max_requests=4, max_blocks_per_request=12)
    kv.attach_sealkv(mgr, chunk_tokens=64, whole_chunks=False)
    disk = DiskPrefix(DiskKVStore(tmp_path / "disk", max_bytes=4 * 1024 * 1024), src, "sealkv-s")
    kv.attach_disk(disk)
    try:
        tokens = list(range(1, 113))  # 7 full blocks (112 tokens) -> S1 at 6 blocks, S2 at 7 blocks
        rid = RequestId("snap-overlap")
        mgr.register_pending(rid, tokens)
        assert kv.allocate(rid, 96, kv.match_prefix(tokens[:96], None))
        kv.commit(rid, 96)
        mgr.seal_eligible(rid, computed_tokens=96)
        assert kv.cache_blocks(rid, tokens[:96], snapshot=True) >= 1

        # Extend by 1 block (< window_blocks=2) so S2's window overlaps S1's window block 5.
        assert kv.allocate(rid, 16)
        kv.commit(rid, 16)
        mgr.seal_eligible(rid, computed_tokens=112)
        assert kv.cache_blocks(rid, tokens[96:112], snapshot=True) >= 1
        disk.flush()
        kv.free(rid)
        mgr.release(rid)

        assert mgr.prefix_cache is not None
        d_all = mgr.prefix_cache.digests(mgr.prefix_cache.root(None), tokens)
        s1_d = d_all[:6]
        s2_d = d_all[:7]

        # Both S1 and S2 must stay resident/restorable despite overlapping window block 5.
        assert mgr.resident_prefix(s1_d, chunk_tokens=64) == 6
        assert mgr.resident_prefix(s2_d, chunk_tokens=64) == 7

        # Drop S1's sink block 0 and sealed block 2 from VRAM while keeping the rest resident.
        b0 = mgr._raw_blocks.lookup(s1_d[0])
        m2 = mgr._sealed_blocks.lookup(_mid_key(s1_d[2]))
        assert b0 is not None
        assert m2 is not None
        _evict_block(mgr._raw_blocks, b0)
        _evict_block(mgr._sealed_blocks, m2)
        promo = mgr.promote_prefix(disk, s1_d, chunk_tokens=64)
        assert promo.snapshot_hit is True
        assert promo.num_blocks == 6
        assert promo.disk_promoted == 2
        assert promo.disk_bytes > 0
        # Window key for S2 must also exist on disk independently.
        assert disk.has(_win_key(s2_d[-1], 5))
        assert disk.has(_win_key(s2_d[-1], 6))
        kv.check_integrity()
    finally:
        disk.close()


@pytest.mark.unit
def test_sealkv_promote_sink_propagates_counts_and_host_sealed_budget(tmp_path: Path) -> None:
    from ayaka.kvcache.sealkv import SealKVPool, SealKVSpec
    from ayaka.kvcache.sealkv_manager import _mid_key

    src = write_tiny_gpt2(tmp_path / "model").directory
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        dtype=DType.FP16,
        codec="sealkv_k4v2",
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=6, device="cpu")
    mgr = SealKVSessionManager(pool, model_id="m", enable_prefix_cache=True)
    group = KVGroup(
        layer_ids=(0,),
        spec=KVSpec(
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            dtype=DType.FP16,
            block_size=16,
            layout=KVLayoutKind.NHD,
            codec="sealkv_k4v2",
        ),
    )
    kv = KVCacheManager([group], [16], max_requests=4, max_blocks_per_request=12)
    kv.attach_sealkv(mgr, chunk_tokens=64, whole_chunks=False)
    raw = pool.raw_pool_view(group)
    host = HostKVStore([raw.group], capacity_blocks=4, pinned=False, allow_pageable=True)
    sealed_cap = mgr.sealed_block_bytes * 2
    kv.attach_storage([raw], host, sealed_budget_bytes=sealed_cap)
    disk = DiskPrefix(DiskKVStore(tmp_path / "disk", max_bytes=4 * 1024 * 1024), src, "sealkv-b")
    kv.attach_disk(disk)
    try:
        tokens = list(range(1, 97))  # 6 blocks: sink 0..1, middle 2..3, window 4..5
        rid = RequestId("seed-b")
        mgr.register_pending(rid, tokens)
        assert kv.allocate(rid, 96, kv.match_prefix(tokens, None))
        kv.commit(rid, 96)
        mgr.seal_eligible(rid, computed_tokens=96)
        assert kv.cache_blocks(rid, tokens, snapshot=True) >= 1
        disk.flush()
        kv.free(rid)
        mgr.release(rid)

        assert mgr.prefix_cache is not None
        digests = mgr.prefix_cache.digests(mgr.prefix_cache.root(None), tokens)
        # Evict sink block 0 -> promote_prefix falls back to sink (since mid not on snapshot match
        # when we pass only sink digests) and must propagate disk_promoted / ram_promoted!
        b0 = mgr._raw_blocks.lookup(digests[0])
        assert b0 is not None
        _evict_block(mgr._raw_blocks, b0)
        sink_promo = mgr.promote_prefix(disk, digests[:2], chunk_tokens=64)
        assert sink_promo.snapshot_hit is False
        assert sink_promo.num_blocks == 2
        assert sink_promo.ram_promoted + sink_promo.disk_promoted == 1

        # Evict 3 sealed blocks into _host_sealed -> strictly bounded to sealed_cap (2 blocks).
        for i in range(3):
            sid = mgr._sealed_blocks.allocate()
            mgr._sealed_blocks.register(sid, _mid_key(b"extra" + bytes([i])))
            mgr._sealed_blocks.free(sid)
            _evict_block(mgr._sealed_blocks, sid)
        assert mgr._host_sealed_bytes <= sealed_cap

        # detach_storage() clears _host_sealed and resets byte counter to 0.
        kv.detach_storage()
        assert mgr._host_sealed_bytes == 0
        assert not mgr._host_sealed
    finally:
        disk.close()
        host.close()


@pytest.mark.unit
def test_sealkv_snapshot_metrics_gated_on_logical_pool_and_cost_gate(tmp_path: Path) -> None:
    from ayaka.kvcache.sealkv import SealKVPool, SealKVSpec
    from ayaka.kvcache.sealkv_manager import _mid_key

    src = write_tiny_gpt2(tmp_path / "model").directory
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=1,
        head_dim=64,
        dtype=DType.FP16,
        codec="sealkv_k4v2",
        sink_blocks=2,
        window_blocks=2,
    )
    pool = SealKVPool(spec, num_raw_blocks=8, num_sealed_blocks=8, device="cpu")
    mgr = SealKVSessionManager(pool, model_id="m", enable_prefix_cache=True)
    group = KVGroup(
        layer_ids=(0,),
        spec=KVSpec(
            num_layers=1,
            num_kv_heads=1,
            head_dim=64,
            dtype=DType.FP16,
            block_size=16,
            layout=KVLayoutKind.NHD,
            codec="sealkv_k4v2",
        ),
    )
    kv = KVCacheManager([group], [8], max_requests=4, max_blocks_per_request=8)
    kv.attach_sealkv(mgr, chunk_tokens=64, whole_chunks=False)
    disk = DiskPrefix(
        DiskKVStore(tmp_path / "disk", max_bytes=4 * 1024 * 1024), src, "sealkv-m", cost_ratio=0.01
    )
    kv.attach_disk(disk)
    try:
        tokens = list(range(1, 97))
        rid = RequestId("seed-m")
        mgr.register_pending(rid, tokens)
        assert kv.allocate(rid, 96, kv.match_prefix(tokens, None))
        kv.commit(rid, 96)
        mgr.seal_eligible(rid, computed_tokens=96)
        assert kv.cache_blocks(rid, tokens, snapshot=True) >= 1
        disk.flush()
        kv.free(rid)
        mgr.release(rid)

        assert mgr.prefix_cache is not None
        digests = mgr.prefix_cache.digests(mgr.prefix_cache.root(None), tokens)

        # 1. Force cost-gate skip on missing sealed block -> cost_gate_skips increments, no hit.
        m2 = mgr._sealed_blocks.lookup(_mid_key(digests[2]))
        assert m2 is not None
        _evict_block(mgr._sealed_blocks, m2)
        disk.record_prefill_rate(1_000_000_000, 1.0)
        query = [*tokens, 999]  # keep 1 tail token uncached so limit reaches full snapshot
        res = kv.match_and_promote_prefix(query, None)
        assert res is not None
        assert res.num_blocks <= 2
        st = kv.tier_stats()
        assert st.cost_gate_skips == 1
        assert st.sealkv_snapshot_hits == 0

        # 2. Allow restore again, but exhaust logical pool so snapshot falls back to sink.
        disk._ewma_prefill_tps = None
        filler_ids = [kv._pools[0].allocate() for _ in range(kv._pools[0].free_count - 1)]
        try:
            res2 = kv.match_and_promote_prefix(query, None)
            assert res2 is not None
            assert res2.num_blocks <= 2
            st2 = kv.tier_stats()
            assert st2.sealkv_snapshot_hits == 0
            assert st2.sealkv_snapshot_blocks == 0
        finally:
            kv._pools[0].free_chain(filler_ids)
    finally:
        disk.close()


@pytest.mark.unit
def test_disk_restore_does_not_block_inflight_decode_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In-flight decoding request keeps stepping while another request's disk read is blocked."""
    from ayaka.core.request import GenerateRequest
    from ayaka.kvcache.disk_store import DiskKVStore

    src = tmp_path / "model"
    write_tiny_gpt2(src, seed=13)
    disk_dir = tmp_path / "disk"
    cfg = replace(
        tiny_engine_config(src, block_size=4, num_blocks=65, max_tokens_per_step=32),
        host_memory=HostMemoryConfig(disk_kv_dir=str(disk_dir), disk_kv_max_mb=8),
    )
    prompt_a = "short decode"
    prompt_b = "abcdefgh" * 8  # 64 chars -> 16 full blocks
    sp_a = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    sp_b = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)

    # 1. Populate disk with prompt_b and capture cold greedy token ids.
    cold_engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        cold_engine.add_request(
            GenerateRequest(request_id=RequestId("b-cold"), prompt=prompt_b, sampling=sp_b)
        )
        cold_b_ids: list[int] = []
        while cold_engine.has_unfinished:
            for out in cold_engine.step():
                if out.request_id == RequestId("b-cold") and out.outputs:
                    cold_b_ids.extend(out.outputs[0].token_ids)
        assert cold_engine.kv.disk_prefix is not None
        cold_engine.kv.disk_prefix.flush()
    finally:
        cold_engine.shutdown()

    # 2. Restart against the same disk dir and block get_block on a threading.Event.
    entered = threading.Event()
    release = threading.Event()
    real_get_block = DiskKVStore.get_block

    def gated_get_block(self: DiskKVStore, digest: bytes) -> bytes | None:
        entered.set()
        assert release.wait(timeout=10.0), "test timed out waiting to release disk read"
        return real_get_block(self, digest)

    monkeypatch.setattr(DiskKVStore, "get_block", gated_get_block)
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        rid_a = RequestId("req-a")
        rid_b = RequestId("req-b")
        engine.add_request(
            GenerateRequest(request_id=rid_a, prompt=prompt_a, sampling=sp_a), stream=True
        )
        a_tokens = 0
        for _ in range(10):
            for out in engine.step():
                if out.request_id == rid_a and out.outputs:
                    a_tokens += len(out.outputs[0].token_ids)
            if a_tokens >= 2:
                break
        assert a_tokens >= 2

        # Add req-b whose prefix is on disk; req-a must keep emitting tokens while get_block blocks.
        engine.add_request(
            GenerateRequest(request_id=rid_b, prompt=prompt_b, sampling=sp_b), stream=True
        )
        a_during_block = 0
        for _ in range(4):
            for out in engine.step():
                if out.request_id == rid_a and out.outputs:
                    a_during_block += len(out.outputs[0].token_ids)
        assert entered.wait(timeout=5.0), "background disk read never started"
        assert a_during_block >= 4, f"req-a stalled while disk read was blocked: {a_during_block}"

        # Release disk reads and confirm req-b restores from disk with exact greedy parity.
        release.set()
        b_ids: list[int] = []
        while engine.has_unfinished:
            for out in engine.step():
                if out.request_id == rid_b and out.outputs:
                    b_ids.extend(out.outputs[0].token_ids)
        assert engine.kv.tier_stats().disk_promoted_blocks > 0
        assert b_ids == cold_b_ids
    finally:
        release.set()
        engine.shutdown()
