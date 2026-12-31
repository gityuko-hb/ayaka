"""Kernels that may overlap with the launch before them have to wait for its results first."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

CSRC = Path(__file__).resolve().parents[2] / "csrc"
SOURCES = [path for path in CSRC.rglob("*.cu*") if "build" not in path.parts]
KERNEL = re.compile(r"__global__\s+void\s+(\w+)\s*\([^{]*?\)\s*\{\s*(?:#if[^\n]*\n\s*)?([^\n]*)")


def _first_statements() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path in SOURCES:
        for name, statement in KERNEL.findall(path.read_text(encoding="utf-8")):
            found.setdefault(name, []).append(statement.strip())
    return found


def test_every_overlapping_kernel_waits_before_it_does_anything() -> None:
    kernels = _first_statements()
    launched = {
        match[1].split("::")[-1]
        for path in SOURCES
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
