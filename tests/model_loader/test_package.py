"""The model_loader package: lazy exports that resolve, and no torch until a model is loaded."""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit


def test_every_public_name_resolves_and_is_listed_by_dir() -> None:
    pytest.importorskip("torch")
    package = importlib.import_module("ayaka.model_loader")

    missing = [name for name in package.__all__ if not hasattr(package, name)]

    assert missing == []
    assert set(package.__all__) <= set(dir(package))


def test_the_public_names() -> None:
    package = importlib.import_module("ayaka.model_loader")

    assert sorted(package.__all__) == [
        "AypkBuildHandle",
        "AypkBuildProgress",
        "CollectiveLoadStats",
        "PACK_QUANT_MODES",
        "PackQuantMode",
        "PackReport",
        "ParallelLoadContext",
        "ShardMode",
        "TensorShardSpec",
        "aypk_cache_path",
        "collective_load_aypk_expert_slabs",
        "collective_load_safetensors",
        "describe_model",
        "infer_shard_spec",
        "load_model",
        "load_model_from_aypk",
        "load_weights",
        "pack_checkpoint",
        "pack_loaded_model",
        "resolve_source",
        "start_aypk_build",
    ]


@pytest.mark.parametrize(
    "module", ["ayaka", "ayaka.model_loader", "ayaka.model_loader.source", "ayaka.models"]
)
def test_importing_does_not_import_torch_or_transformers(module: str) -> None:
    program = (
        "import sys\n"
        f"import {module}\n"
        "import ayaka.model_loader as loader\n"
        "loader.__all__\n"
        "dir(loader)\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
        "assert 'transformers' not in sys.modules, 'transformers was imported'\n"
        "assert 'huggingface_hub' not in sys.modules, 'huggingface_hub was imported'\n"
    )

    result = subprocess.run(  # noqa: S603  # fixed argv, no input from outside
        [sys.executable, "-I", "-c", program], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
