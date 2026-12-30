"""From a model name to a model that is ready to run.

``resolve_source`` turns a local directory or a Hugging Face repo id into a directory of
files; ``load_model`` builds the architecture its ``config.json`` names and streams the
safetensors weights into it; ``load_weights`` fills a model that already exists.

Public names are resolved from their submodule on first access. The loader imports torch,
so importing this package does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.model_loader.aypk_builder import (
        AypkBuildHandle,
        AypkBuildProgress,
        start_aypk_build,
    )
    from ayaka.model_loader.collective import (
        CollectiveLoadStats,
        ParallelLoadContext,
        ShardMode,
        TensorShardSpec,
        collective_load_aypk_expert_slabs,
        collective_load_safetensors,
        infer_shard_spec,
    )
    from ayaka.model_loader.loader import describe_model, load_model, load_weights
    from ayaka.model_loader.packer import (
        PACK_QUANT_MODES,
        PackQuantMode,
        PackReport,
        aypk_cache_path,
        load_model_from_aypk,
        pack_checkpoint,
        pack_loaded_model,
    )
    from ayaka.model_loader.source import resolve_source

__all__ = [
    "PACK_QUANT_MODES",
    "AypkBuildHandle",
    "AypkBuildProgress",
    "CollectiveLoadStats",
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

_EXPORTS = {
    "aypk_builder": ("AypkBuildHandle", "AypkBuildProgress", "start_aypk_build"),
    "collective": (
        "CollectiveLoadStats",
        "ParallelLoadContext",
        "ShardMode",
        "TensorShardSpec",
        "collective_load_aypk_expert_slabs",
        "collective_load_safetensors",
        "infer_shard_spec",
    ),
    "loader": ("describe_model", "load_model", "load_weights"),
    "packer": (
        "PACK_QUANT_MODES",
        "PackQuantMode",
        "PackReport",
        "aypk_cache_path",
        "load_model_from_aypk",
        "pack_checkpoint",
        "pack_loaded_model",
    ),
    "source": ("resolve_source",),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
