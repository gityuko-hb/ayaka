"""The build script of the native CUDA kernels: what it asks CMake for and what it reads back."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_SCRIPT = Path(__file__).resolve().parents[1] / "csrc" / "build_kernels.py"

#: Shortened output of `cuobjdump -res-usage` from CUDA 13.0 for a library with two architectures.
_DUMP = """
Fatbin elf code:
================
arch = sm_89
code version = [1,8]
Resource usage:
 Common:
  GLOBAL:0
 Function _Z6gemm_aPKf:
  REG:38 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:388 TEXTURE:0 SURFACE:0 SAMPLER:0

Fatbin elf code:
================
arch = sm_90a
Resource usage:
 Common:
  GLOBAL:0
 Function _Z6gemm_aPKf:
  REG:255 STACK:16 SHARED:4096 LOCAL:128 CONSTANT[0]:388 TEXTURE:0 SURFACE:0 SAMPLER:0
"""


@pytest.fixture(scope="module")
def script() -> Any:
    spec = importlib.util.spec_from_file_location("build_kernels", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_kernels"] = module
    spec.loader.exec_module(module)
    return module


def test_a_build_without_archs_forgets_those_of_the_last_one(script: Any) -> None:
    chosen = script.configure_command("cmake", archs="86", config="Release")
    assert "-DCMAKE_CUDA_ARCHITECTURES=86" in chosen
    default = script.configure_command("cmake", archs=None, config="Release")
    assert "-UCMAKE_CUDA_ARCHITECTURES" in default
    assert not any(part.startswith("-DCMAKE_CUDA_ARCHITECTURES") for part in default)


def test_usage_is_read_per_architecture(script: Any) -> None:
    first, second = script.parse_usage(_DUMP)
    assert first == ("sm_89", "_Z6gemm_aPKf", 38, 4096, 0)
    assert second.arch == "sm_90a"
    assert second.stack_bytes == 144
