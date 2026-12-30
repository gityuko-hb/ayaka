"""DCA graph policy is decided before any CUDA capture begins."""

from __future__ import annotations

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.model import DualChunkAttentionConfig, ModelConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.errors import ConfigError
from ayaka.engine.build import _resolve_dca_graphs

pytestmark = pytest.mark.unit


def test_dca_graph_policy() -> None:
    from unittest.mock import Mock

    model = Mock(spec=ModelConfig)
    model.dual_chunk_attention = DualChunkAttentionConfig(chunk_size=96, local_size=32)
    source = ModelSourceConfig("tiny")
    auto = EngineConfig(source=source, device=DeviceConfig(device="cuda"))
    assert not _resolve_dca_graphs(auto, model).device.uses_cuda_graph
    explicit = EngineConfig(source=source, device=DeviceConfig(device="cuda", cuda_graph=True))
    with pytest.raises(ConfigError, match="eager"):
        _resolve_dca_graphs(explicit, model)
    model.dual_chunk_attention = None
    assert _resolve_dca_graphs(explicit, model) is explicit
