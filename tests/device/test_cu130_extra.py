"""The ``cu130`` extra installs what ayaka needs to find an NVIDIA GPU.

``ayaka.device.info`` finds GPUs and reads their free memory through NVML (the ``pynvml`` module
of ``nvidia-ml-py``). Before this test, only the ``flashinfer`` extra brought it in, so a
``uv sync --extra cu130`` install saw no GPU: the memory plan refused ``--device cuda`` with
``no cuda device was found`` although torch could use the card.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _names(requirements: list[str]) -> set[str]:
    return {re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0] for requirement in requirements}


def test_the_cuda_extra_installs_the_nvml_binding_the_device_probe_imports() -> None:
    extras = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]

    assert "nvidia-ml-py" in _names(extras["cu130"])
