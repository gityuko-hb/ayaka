"""What ``thinkingmachines/Inkling-2-Mini`` publishes, as far as tests need it.

Read from the repository at revision ``5703cc202c340ac1bfcaa761345d5fd4cfc1d21c``: ``config.json``,
``model.safetensors.index.json`` (tensor names and ``total_size``) and ``hf_quant_config.json``.
"""

from __future__ import annotations

from typing import Any, Final

__all__ = ["OFFICIAL_CONFIG", "OFFICIAL_TOTAL_SIZE", "official_expert_names"]

#: ``metadata.total_size`` of the index: every tensor of the main file, the vision tower included.
OFFICIAL_TOTAL_SIZE: Final = 19_525_870_752

OFFICIAL_CONFIG: Final[dict[str, Any]] = {
    "dtype": "bfloat16",
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "model_type": "inkling2_loop",
    "eos_token_id": 200006,
    "text_config": {
        "model_type": "inkling2_loop_text",
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "q_bias": False,
        "o_bias": False,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "use_value_norm_no_gamma": True,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [layer for layer in range(24) if (layer + 1) % 6],
        "sconv_kernel_size": 4,
        "unpadded_vocab_size": 200058,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": 128,
        "swa_num_attention_heads": 24,
        "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": True,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": True,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        },
    },
    "vision_config": {
        "model_type": "inkling2_vision",
        "text_hidden_size": 2304,
        "temporal_patch_size": 2,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 4096,
        "projector_bias": False,
        "hidden_size": 1024,
        "num_hidden_layers": 23,
        "num_attention_heads": 16,
        "mlp_ratio": 4.0,
        "posemb_grid_size": 32,
        "layer_norm_eps": 1e-05,
    },
    "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
}


def official_expert_names() -> list[str]:
    """The expert tensors of the index: layers 0-19 have the two outer-scale tensors of NVFP4."""
    names: list[str] = []
    for layer in range(24):
        for part in ("w13", "w2"):
            base = f"model.llm.layers.{layer}.mlp.experts.{part}_weight"
            names += [base, f"{base}_scale"]
            if layer < 20:
                names += [f"{base}_amax", f"{base}_outer_scale_denominator"]
    return names
