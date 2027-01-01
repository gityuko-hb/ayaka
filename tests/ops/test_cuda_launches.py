"""Kernels that may overlap with the launch before them have to wait for its results first."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

CSRC = Path(__file__).resolve().parents[2] / "csrc"
_CUDA_SUFFIXES = frozenset({".cu", ".cuh"})
KERNEL = re.compile(r"__global__\s+void\s+(\w+)\s*\([^{]*?\)\s*\{\s*(?:#if[^\n]*\n\s*)?([^\n]*)")


def _cuda_sources(root: Path) -> list[Path]:
    """Collect ``.cu`` and ``.cuh`` source files under ``root``, skipping CMake build trees."""
    sources: list[Path] = []
    stack = [root]
    while stack:
        current = stack.pop()
        if not current.is_dir():
            continue
        if current != root and (
            current.name == "build"
            or (current / "CMakeCache.txt").exists()
            or (current / "CMakeFiles").is_dir()
        ):
            continue
        for entry in sorted(current.iterdir()):
            if entry.is_dir():
                stack.append(entry)
            elif entry.suffix in _CUDA_SUFFIXES:
                sources.append(entry)
    return sorted(sources)


def _first_statements(sources: list[Path]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in sources:
        for name, statement in KERNEL.findall(path.read_text(encoding="utf-8")):
            found.setdefault(name, []).append(statement.strip())
    return found


def test_every_overlapping_kernel_waits_before_it_does_anything() -> None:
    sources = _cuda_sources(CSRC)
    kernels = _first_statements(sources)
    launched = {
        match[1].split("::")[-1]
        for path in sources
        for match in re.finditer(r"ayaka::launch\(\s*([\w:]+)", path.read_text(encoding="utf-8"))
    }
    assert len(launched) > 20
    late = [
        name
        for name in sorted(launched)
        for statement in kernels[name]
        if statement != "ayaka::ptx::pdl_enter();"
    ]
    assert not late, f"{late} are started by ayaka::launch and do not begin with pdl_enter()"


def test_cuda_source_scan_skips_custom_cmake_build_dirs_and_binary_artifacts(
    tmp_path: Path,
) -> None:
    """Custom CMake dirs (e.g. ``csrc/win``) with ``.cu.obj`` / ``.cubin`` must not be scanned."""
    good = tmp_path / "ops" / "sample.cu"
    good.parent.mkdir(parents=True)
    good.write_text("__global__ void k() {\n    ayaka::ptx::pdl_enter();\n}\n", encoding="utf-8")

    win_build = tmp_path / "win"
    win_build.mkdir()
    (win_build / "CMakeCache.txt").write_text("# cache\n", encoding="utf-8")
    (win_build / "sample.cu.obj").write_bytes(b"\xff\xfe\x00\x80invalid utf-8")
    (win_build / "sample.cubin").write_bytes(b"\x7fELF\xff\xfe")
    (win_build / "generated.cu").write_text("not a source\n", encoding="utf-8")

    assert _cuda_sources(tmp_path) == [good]
