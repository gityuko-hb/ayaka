"""Unit and Python-vs-Rust parity tests for :mod:`ayaka.kvcache.backend`."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from ayaka.core.types import RequestId
from ayaka.kvcache.backend import (
    BlockLedgerBackend,
    NativeBlockLedgerBackend,
    NativePrefixBackend,
    PrefixBackend,
    PythonBlockLedgerBackend,
    PythonPrefixBackend,
    create_kv_backend,
    create_prefix_backend,
)
from ayaka.kvcache.prefix.hashing import ChainRoot

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_built_native_lib() -> Path | None:
    target_dir = _REPO_ROOT / "rust" / "target"
    candidates = [
        target_dir / "release" / "ayaka_native.dll",
        target_dir / "release" / "libayaka_native.so",
        target_dir / "release" / "libayaka_native.dylib",
        target_dir / "debug" / "ayaka_native.dll",
        target_dir / "debug" / "libayaka_native.so",
        target_dir / "debug" / "libayaka_native.dylib",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


@pytest.fixture
def loaded_ayaka_native(tmp_path: Path) -> Iterator[bool]:
    """Load compiled ``ayaka_native`` into ``sys.modules`` for the duration of a test if built."""
    if "ayaka_native" in sys.modules:
        yield True
        return
    lib = _find_built_native_lib()
    if lib is None:
        yield False
        return
    suffix = ".pyd" if sys.platform == "win32" else ".so"
    staged = tmp_path / f"ayaka_native{suffix}"
    shutil.copy2(lib, staged)
    spec = importlib.util.spec_from_file_location("ayaka_native", staged)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ayaka_native"] = module
    try:
        spec.loader.exec_module(module)
        yield True
    finally:
        sys.modules.pop("ayaka_native", None)


def _run_kv_and_prefix_scenario(
    kv: BlockLedgerBackend,
    prefix: PrefixBackend,
) -> tuple[
    tuple[bool, ...],
    tuple[tuple[int, ...], ...],
    bytes,
    tuple[bytes, ...],
    int,
    int,
    tuple[tuple[int, ...], ...],
    np.ndarray,
    tuple[int, ...],
    tuple[int, ...],
    int,
]:
    table_buf = np.zeros((2, 4, 8), dtype=np.int32)
    prompt_a = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=np.uint32)
    m0 = prefix.match_and_hash(prompt_a, kv, salt="tenant-a")
    assert not m0.hit
    assert len(m0.digests) == 2

    req_a = RequestId("req-a")
    req_b = RequestId("req-b")
    granted1, _ = kv.allocate_batch([(req_a, len(prompt_a), None)], table_out=table_buf)
    blocks_a = kv.blocks_of(req_a)
    added = kv.commit_batch([(req_a, len(prompt_a))], [(req_a, m0.digests)])
    assert added == 2
    kv.free_requests([req_a], table_out=table_buf)

    prompt_b = np.array([10, 20, 30, 40, 50, 60, 70, 80, 999], dtype=np.uint32)
    m1 = prefix.match_and_hash(prompt_b, kv, salt="tenant-a")
    granted2, _ = kv.allocate_batch(
        [(req_b, len(prompt_b) - m1.num_tokens, m1.blocks)],
        table_out=table_buf,
    )
    assert granted2 == (True,)
    snap_table = table_buf.copy()
    stats = kv.stats()
    kv.check_integrity()
    kv.free_requests([req_b], table_out=table_buf)
    kv.check_integrity()
    return (
        granted1,
        blocks_a,
        m1.root,
        m1.digests,
        m1.num_blocks,
        m1.num_tokens,
        m1.blocks,
        snap_table,
        stats.free_blocks,
        stats.cached_blocks,
        stats.evictions,
    )


def test_python_kv_and_prefix_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ``ayaka_native`` is absent, factory functions cleanly fall back to pure Python."""
    monkeypatch.setattr("ayaka.kvcache.backend._load_native_module", lambda: None)
    root = ChainRoot(model_id="qwen3", dtype="bf16", codec="raw", block_size=4)
    kv = create_kv_backend([12, 12], 4, 4, 8, prefer_native=True)
    prefix = create_prefix_backend(root, prefer_native=True)

    assert not kv.is_native
    assert not prefix.is_native
    assert isinstance(kv, PythonBlockLedgerBackend)
    assert isinstance(prefix, PythonPrefixBackend)

    result = _run_kv_and_prefix_scenario(kv, prefix)
    assert result[4] == 2
    assert result[5] == 8


def test_python_vs_rust_kv_and_prefix_parity(loaded_ayaka_native: bool) -> None:
    """Native Rust KV bookkeeper + prefix matcher match pure Python byte-for-byte."""
    if not loaded_ayaka_native:
        pytest.skip("ayaka_native Rust extension not built in rust/target")

    root = ChainRoot(
        model_id="glm-5.4",
        dtype="fp16",
        codec="fp8_e4m3",
        block_size=4,
    )
    py_kv = PythonBlockLedgerBackend([12, 12], 4, 4, 8)
    py_prefix = PythonPrefixBackend(root)
    rs_kv = NativeBlockLedgerBackend([12, 12], 4, 4, 8)
    rs_prefix = NativePrefixBackend(root)

    assert rs_kv.is_native
    assert rs_prefix.is_native

    py_res = _run_kv_and_prefix_scenario(py_kv, py_prefix)
    rs_res = _run_kv_and_prefix_scenario(rs_kv, rs_prefix)

    assert py_res[:7] == rs_res[:7]
    assert np.array_equal(py_res[7], rs_res[7])
    assert py_res[8:] == rs_res[8:]
