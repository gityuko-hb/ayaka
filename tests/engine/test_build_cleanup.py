"""Lifecycle cleanup tests for ``build_engine`` failures after resource creation."""

from __future__ import annotations

import dataclasses
import threading
from typing import Any

import pytest

from ayaka.configs.tokenizer import TokenizerConfig

torch: Any = pytest.importorskip("torch")

from ayaka.engine import build as build_mod  # noqa: E402
from tiny_model import (  # noqa: E402  # needs the importorskip above
    TinyCheckpoint,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("build-cleanup"))


def _dispatch_threads() -> int:
    return sum(
        1 for t in threading.enumerate() if t.name == "ayaka-encode-dispatch" and t.is_alive()
    )


def test_build_engine_closes_tokenizer_service_on_mid_build_failure(
    checkpoint: TinyCheckpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ayaka.engine.speculation as speculation_mod

    base = tiny_engine_config(checkpoint.directory)
    cfg = dataclasses.replace(
        base,
        tokenizer=TokenizerConfig(tokenizer="tiny", offline=True, encode_pool_workers=1),
    )

    def boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic mid-build failure")

    monkeypatch.setattr(speculation_mod, "build_speculation", boom)

    before = _dispatch_threads()
    with pytest.raises(RuntimeError, match="synthetic mid-build failure"):
        build_mod.build_engine(cfg, tokenizer=tiny_tokenizer())

    assert _dispatch_threads() == before
