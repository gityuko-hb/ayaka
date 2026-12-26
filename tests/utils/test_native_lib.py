"""Where the native library is looked up, and what is said when it is not there."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from ayaka.utils import native_lib

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _restore_library(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give later tests back the library this process had."""
    monkeypatch.delenv("AYAKA_CUDA_KERNELS_LIB", raising=False)
    monkeypatch.setattr(native_lib, "_warned_missing", False)
    yield
    monkeypatch.undo()
    native_lib.load_native_kernels(reload=True)


def test_the_environment_names_the_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    library = tmp_path / "custom_kernels.so"
    monkeypatch.setattr(native_lib, "_candidate_dirs", lambda: (tmp_path / "staged",))
    monkeypatch.setenv("AYAKA_CUDA_KERNELS_LIB", str(library))
    assert native_lib.native_kernels_path() is None  # named but missing
    library.write_bytes(b"")
    assert native_lib.native_kernels_path() == library


def test_a_missing_library_is_reported_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(native_lib, "_candidate_dirs", lambda: (tmp_path,))
    with caplog.at_level(logging.WARNING, logger="ayaka.native_lib"):
        assert native_lib.load_native_kernels(reload=True) is None
        assert native_lib.load_native_kernels(reload=True) is None
    assert len(caplog.records) == 1
    assert "build_kernels.py" in caplog.records[0].getMessage()


def test_a_broken_library_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    broken = tmp_path / "broken.so"
    broken.write_bytes(b"not a library")
    monkeypatch.setenv("AYAKA_CUDA_KERNELS_LIB", str(broken))
    with caplog.at_level(logging.WARNING, logger="ayaka.native_lib"):
        assert native_lib.load_native_kernels(reload=True) is None
    assert str(broken) in caplog.records[0].getMessage()
