"""What the memory plan of a SealKV engine prices besides its sealed blocks.

The planner used to price the sealed blocks alone while the engine also allocated the raw
Sink/Window ring and a plain pool, so ``--kv-dtype sealkv_k4v4`` ran out of device memory at
start-up (Qwen3-8B on an L4).
"""

from __future__ import annotations

import pytest

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import ConfigError
from ayaka.core.types import KVLayoutKind
from ayaka.engine._plan_helpers import compute_budget
from ayaka.kvcache.sealkv import SEALKV_K4V4_CODEC, SealKVSpec, sealkv_fixed_device_bytes
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.utils.dtypes import DType

pytestmark = pytest.mark.unit

_GIB = 1 << 30
_CHUNK = 2048


def _group(codec: str) -> KVGroup:
    # Qwen3-8B's attention geometry.
    spec = KVSpec(
        num_layers=36,
        num_kv_heads=8,
        head_dim=128,
        block_size=16,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
        codec=codec,
    )
    return KVGroup(layer_ids=tuple(range(36)), spec=spec)


def _blocks(group: KVGroup, fixed: int) -> int:
    config = EngineConfig(
        source=ModelSourceConfig("unused", offline=True),
        device=DeviceConfig(device="cpu", dtype=DType.BF16),
        cache=CacheConfig(block_size=16),
        scheduler=SchedulerConfig(max_running=16),
    )
    plan = compute_budget(config, (group,), None, 0, 8 * _GIB, 1024, None, sealkv_fixed_bytes=fixed)
    return plan.kv_blocks[0]


def test_the_plan_takes_the_raw_ring_out_of_the_sealed_blocks() -> None:
    group = _group(SEALKV_K4V4_CODEC)
    seal = SealKVSpec.from_kv_spec(group.spec)
    one = sealkv_fixed_device_bytes(seal, max_running=1, chunk_tokens=_CHUNK)
    many = sealkv_fixed_device_bytes(seal, max_running=16, chunk_tokens=_CHUNK)
    per_block = group.spec.bytes_per_block()
    # Every byte of the larger ring comes out of the sealed blocks, and the sum stays in budget.
    lost = _blocks(group, one) - _blocks(group, many)
    assert lost == pytest.approx((many - one) / per_block, abs=1)
    assert _blocks(group, many) * per_block + many <= int(8 * _GIB * CacheConfig().memory_ratio)


def test_a_plain_group_is_not_charged_for_sealkv() -> None:
    group = _group("raw")
    assert _blocks(group, 0) == _blocks(group, 4 * _GIB)


def test_sealkv_refuses_the_host_tier_that_copies_the_plain_pool() -> None:
    with pytest.raises(ConfigError) as caught:
        EngineConfig(
            source=ModelSourceConfig("unused", offline=True),
            device=DeviceConfig(device="cpu", dtype=DType.BF16),
            cache=CacheConfig(block_size=16, kv_dtype="sealkv_k4v4"),
            host_memory=HostMemoryConfig(enabled=True),
        )
    assert caught.value.code == "SEALKV_WITH_HOST_KV"
