"""Config and CLI validation tests for opt-in SealKV Tiered mode."""

from __future__ import annotations

import pytest

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.speculative import SpeculativeConfig
from ayaka.core.errors import ConfigError
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.entrypoints.cli.command import _engine_config  # pyright: ignore[reportPrivateUsage]

pytestmark = pytest.mark.unit


def test_cache_config_defaults_keep_sealkv_tiered_off() -> None:
    cfg = CacheConfig()
    assert cfg.kv_dtype == "auto"
    assert cfg.sealkv_tiered is False
    assert cfg.sealkv_group_budget == 64
    assert cfg.sealkv_read_mode == "guard"
    assert cfg.sealkv_guard_policy == "calibrated"
    assert cfg.sealkv_guard_eps == 0.05
    assert cfg.sealkv_index_layout == "guard_box4"


def test_cache_config_rejects_invalid_sealkv_tiered_options() -> None:
    with pytest.raises(ValueError, match="sealkv_group_budget"):
        CacheConfig(sealkv_group_budget=0)
    with pytest.raises(ConfigError):
        CacheConfig(sealkv_guard_eps=0.0)
    with pytest.raises(ConfigError):
        CacheConfig(sealkv_guard_eps=1.0)
    with pytest.raises(ConfigError):
        CacheConfig(sealkv_read_mode="tail", sealkv_index_layout="compact")
    with pytest.raises(ConfigError):
        CacheConfig(sealkv_read_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        CacheConfig(sealkv_guard_policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        CacheConfig(sealkv_index_layout="invalid")  # type: ignore[arg-type]


def test_engine_config_validates_sealkv_tiered_combinations() -> None:
    src = ModelSourceConfig("dummy/model")

    # Valid opt-in combo
    ok = EngineConfig(
        source=src,
        device=DeviceConfig(device="cpu"),
        cache=CacheConfig(
            kv_dtype="sealkv_k4v2",
            block_size=16,
            sealkv_tiered=True,
            sealkv_group_budget=32,
            sealkv_read_mode="guard",
            sealkv_guard_policy="calibrated",
            sealkv_guard_eps=0.05,
            sealkv_index_layout="guard_box4",
        ),
    )
    assert ok.cache.sealkv_tiered is True

    # Requires SealKV kv_dtype
    with pytest.raises(ConfigError, match="sealkv_tiered requires a SealKV"):
        EngineConfig(
            source=src,
            cache=CacheConfig(kv_dtype="auto", sealkv_tiered=True),
        )

    # Requires block_size == 16
    with pytest.raises(ConfigError, match="block_size == 16"):
        EngineConfig(
            source=src,
            cache=CacheConfig(kv_dtype="sealkv_k4v2", block_size=32, sealkv_tiered=True),
        )

    # Rejects --host-kv combined with --sealkv-tiered
    with pytest.raises(ConfigError, match="do not combine with --host-kv"):
        EngineConfig(
            source=src,
            device=DeviceConfig(device="cuda"),
            cache=CacheConfig(kv_dtype="sealkv_k4v2", sealkv_tiered=True),
            host_memory=HostMemoryConfig(enabled=True, host_codec="raw"),
        )

    # Rejects MTP + SealKV Tiered
    with pytest.raises(ConfigError, match="MTP"):
        EngineConfig(
            source=src,
            cache=CacheConfig(kv_dtype="sealkv_k4v2", sealkv_tiered=True),
            speculative=SpeculativeConfig(enabled=True, method="mtp"),
        )


def test_cli_flags_roundtrip_into_engine_config() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "plan",
            "dummy/model",
            "--kv-dtype",
            "sealkv_v2_k4v2",
            "--sealkv-tiered",
            "--sealkv-group-budget",
            "48",
            "--sealkv-read-mode",
            "tail",
            "--sealkv-guard-policy",
            "certified",
            "--sealkv-guard-eps",
            "0.02",
            "--sealkv-index-layout",
            "tail",
        ]
    )
    cfg = _engine_config(args)
    assert cfg.cache.kv_dtype == "sealkv_v2_k4v2"
    assert cfg.cache.sealkv_tiered is True
    assert cfg.cache.sealkv_group_budget == 48
    assert cfg.cache.sealkv_read_mode == "tail"
    assert cfg.cache.sealkv_guard_policy == "certified"
    assert cfg.cache.sealkv_guard_eps == pytest.approx(0.02)
    assert cfg.cache.sealkv_index_layout == "tail"
