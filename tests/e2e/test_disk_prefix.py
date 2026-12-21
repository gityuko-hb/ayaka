"""A hit must describe data actually present in the live physical KV pool."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch

from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import RequestId
from ayaka.engine.build import build_engine
from ayaka.kvcache.disk_prefix import DiskPrefix
from ayaka.kvcache.disk_store import DiskKVStore
from tiny_model import tiny_engine_config, tiny_tokenizer, write_tiny_gpt2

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
    prompt = "a" * 64
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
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
