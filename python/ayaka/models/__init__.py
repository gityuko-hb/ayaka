"""Model architectures: the :class:`CausalLM` contract, the registry and the models themselves.

A model is built from a ``ModelConfig`` and the ops backend, runs a step through
``ayaka.layers`` and owns the translation from its checkpoint's tensors to its
parameters. Reading the checkpoint is ``ayaka.model_loader``'s job.

Public names are resolved from their submodule on first access, and the
submodules that define models import torch, so importing this package does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ayaka.utils.lazy_exports import build_lazy_exports

if TYPE_CHECKING:
    from ayaka.models.base import CausalLM
    from ayaka.models.deepseek_mla import DeepseekV2ForCausalLM, DeepseekV3ForCausalLM
    from ayaka.models.dflash import (
        DFlashAttention,
        DFlashConfig,
        DFlashDecoderLayer,
        DFlashDraftModel,
        describe_dflash_bytes,
        describe_dflash_kv_bytes_per_token,
        load_dflash_draft_model,
    )
    from ayaka.models.gemma4 import Gemma4ForConditionalGeneration
    from ayaka.models.gpt2 import GPT2LMHeadModel
    from ayaka.models.gpt_oss import GptOssForCausalLM
    from ayaka.models.llama import LlamaForCausalLM
    from ayaka.models.mimo import (
        MiMoForCausalLM,
        MiMoMTPLayer,
        describe_mimo_mtp_bytes,
        load_mimo_mtp_layer,
    )
    from ayaka.models.olmoe import OlmoeForCausalLM
    from ayaka.models.phi3 import Phi3ForCausalLM
    from ayaka.models.qwen2 import Qwen2ForCausalLM
    from ayaka.models.qwen3 import Qwen3ForCausalLM
    from ayaka.models.qwen3_5 import (
        Qwen3_5ForConditionalGeneration,
        Qwen3_5MoeForConditionalGeneration,
    )
    from ayaka.models.qwen3_5_mtp import (
        Qwen3_5MTPLayer,
        describe_qwen3_5_mtp_bytes,
        is_qwen3_5_architecture,
        load_qwen3_5_mtp_layer,
    )
    from ayaka.models.qwen3_moe import Qwen3MoeForCausalLM
    from ayaka.models.registry import register_model, resolve_model

__all__ = [
    "CausalLM",
    "DFlashAttention",
    "DFlashConfig",
    "DFlashDecoderLayer",
    "DFlashDraftModel",
    "DeepseekV2ForCausalLM",
    "DeepseekV3ForCausalLM",
    "GPT2LMHeadModel",
    "Gemma4ForConditionalGeneration",
    "GptOssForCausalLM",
    "LlamaForCausalLM",
    "MiMoForCausalLM",
    "MiMoMTPLayer",
    "OlmoeForCausalLM",
    "Phi3ForCausalLM",
    "Qwen2ForCausalLM",
    "Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5MTPLayer",
    "Qwen3_5MoeForConditionalGeneration",
    "describe_dflash_bytes",
    "describe_dflash_kv_bytes_per_token",
    "describe_mimo_mtp_bytes",
    "describe_qwen3_5_mtp_bytes",
    "is_qwen3_5_architecture",
    "load_dflash_draft_model",
    "load_mimo_mtp_layer",
    "load_qwen3_5_mtp_layer",
    "register_model",
    "resolve_model",
]

_EXPORTS = {
    "base": ("CausalLM",),
    "deepseek_mla": ("DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"),
    "gemma4": ("Gemma4ForConditionalGeneration",),
    "dflash": (
        "DFlashAttention",
        "DFlashConfig",
        "DFlashDecoderLayer",
        "DFlashDraftModel",
        "describe_dflash_bytes",
        "describe_dflash_kv_bytes_per_token",
        "load_dflash_draft_model",
    ),
    "gpt2": ("GPT2LMHeadModel",),
    "gpt_oss": ("GptOssForCausalLM",),
    "llama": ("LlamaForCausalLM",),
    "mimo": (
        "MiMoForCausalLM",
        "MiMoMTPLayer",
        "describe_mimo_mtp_bytes",
        "load_mimo_mtp_layer",
    ),
    "olmoe": ("OlmoeForCausalLM",),
    "phi3": ("Phi3ForCausalLM",),
    "qwen2": ("Qwen2ForCausalLM",),
    "qwen3": ("Qwen3ForCausalLM",),
    "qwen3_5": ("Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"),
    "qwen3_5_mtp": (
        "Qwen3_5MTPLayer",
        "describe_qwen3_5_mtp_bytes",
        "is_qwen3_5_architecture",
        "load_qwen3_5_mtp_layer",
    ),
    "qwen3_moe": ("Qwen3MoeForCausalLM",),
    "registry": ("register_model", "resolve_model"),
}

__getattr__, __dir__ = build_lazy_exports(__name__, _EXPORTS, globals())
