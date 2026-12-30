"""Regression test: AYPK builders must pass ``O_BINARY`` when opening binary files."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.model_loader.aypk_builder import start_aypk_build  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.aypk import AypkFile  # noqa: E402
from tiny_model import write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def test_aypk_builders_pass_o_binary_when_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = write_tiny_gpt2(tmp_path / "tiny-gpt2")
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))

    # Simulate Windows' O_BINARY constant even on POSIX so regressions are caught in Linux CI.
    fake_o_binary = getattr(os, "O_BINARY", 0x8000)
    monkeypatch.setattr(os, "O_BINARY", fake_o_binary, raising=False)

    real_open = os.open
    seen_flags: list[tuple[str, int]] = []

    def spy_open(path: Any, flags: int, mode: int = 0o777, *args: Any, **kwargs: Any) -> int:
        path_str = str(os.fspath(path))
        if path_str.endswith(".part"):
            seen_flags.append((path_str, flags))
            real_flags = flags & ~fake_o_binary if os.name != "nt" else flags
            return real_open(path, real_flags, mode, *args, **kwargs)
        return real_open(path, flags, mode, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy_open)

    # 1. Standalone streaming builder (start_aypk_build)
    out_stream = tmp_path / "stream.ayaka"
    report = start_aypk_build(
        str(ckpt.directory), out_stream, compute_dtype=DType.FP32, fsync=False
    ).wait(timeout=30.0)
    assert report.output_path == out_stream
    assert out_stream.is_file()

    # 2. Streaming TeePackWriter triggered by load_model(..., pack_cache="auto")
    auto_src = ModelSourceConfig(str(ckpt.directory), offline=True, pack_cache="auto")
    model = load_model(auto_src, DeviceConfig(dtype=DType.FP32))
    handle = getattr(model, "_aypk_build_handle", None)
    assert handle is not None
    tee_report = handle.wait(timeout=30.0)
    assert tee_report.output_path.is_file()

    assert len(seen_flags) == 2
    for path_str, flags in seen_flags:
        assert flags & fake_o_binary, f"os.open({path_str!r}) missing O_BINARY flag"

    # Confirm both AYPK files open and pass full validation cleanly.
    with AypkFile(out_stream) as aypk:
        assert len(aypk.tensors) > 0
    with AypkFile(tee_report.output_path) as aypk_tee:
        assert len(aypk_tee.tensors) > 0
