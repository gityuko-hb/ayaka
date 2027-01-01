"""Qwen3.5 hybrid linear-attention (Gated DeltaNet) and full-attention language model."""

from __future__ import annotations

import re
import threading
from typing import TYPE_CHECKING, ClassVar, Final

import torch
from torch import nn

from ayaka.core.errors import ModelLoadError
from ayaka.kvcache.storage.spec import (
    KVGroup,
    KVSpec,
    RecurrentStateGroup,
    RecurrentStateSpec,
)
from ayaka.layers.attention.linear import GatedDeltaNetAttention
from ayaka.layers.embedding.token import LMHead, TokenEmbedding
from ayaka.layers.ffn.dense import GatedMLP
from ayaka.layers.ffn.moe import MoEBlock
from ayaka.layers.linear import Linear
from ayaka.layers.norm import RMSNorm
from ayaka.layers.rope import RotaryEmbedding
from ayaka.models._moe import expert_parts
from ayaka.models._vision_common import VisionLifecycle
from ayaka.models._vision_qwen3_5 import Qwen3_5VisionTower
from ayaka.models.base import CausalLM
from ayaka.ops.kvcache import RAW_CODEC
from ayaka.utils.dtypes import DType
from ayaka.weights.mapping import WeightMapping
from ayaka.weights.spec import TensorSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from pathlib import Path

    from ayaka.configs.model import ModelConfig
    from ayaka.core.multimodal import ImageInput, ImageSpan
    from ayaka.core.types import KVLayoutKind
    from ayaka.layers.context import ForwardContext
    from ayaka.layers.embedding.pruned import PrunedHeadDescriptor
    from ayaka.layers.quantization.method import QuantMethod
    from ayaka.memory.placement import WeightRole
    from ayaka.ops.backend import OpsBackend
    from ayaka.weights.quant import QuantFormat
    from ayaka.weights.quant_plan import QuantPlan

__all__ = ["Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"]

_PREFIX: Final = r"model\.(?:language_model\.)?"
_RENAMES: Final = (
    (rf"{_PREFIX}embed_tokens\.weight", r"embed_tokens.weight"),
    (rf"{_PREFIX}norm\.weight", r"norm.weight"),
    (
        rf"{_PREFIX}layers\.(\d+)\.(input_layernorm|post_attention_layernorm)\.weight",
        r"layers.\1.\2.weight",
    ),
    (
        rf"{_PREFIX}layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)\.weight",
        r"layers.\1.attn.\2.weight",
    ),
    (
        rf"{_PREFIX}layers\.(\d+)\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)\.weight",
        r"layers.\1.attn.\2.weight",
    ),
    (rf"{_PREFIX}layers\.(\d+)\.linear_attn\.conv1d\.weight", r"layers.\1.attn.conv1d_weight"),
    (rf"{_PREFIX}layers\.(\d+)\.linear_attn\.A_log", r"layers.\1.attn.a_log"),
    (rf"{_PREFIX}layers\.(\d+)\.linear_attn\.dt_bias", r"layers.\1.attn.dt_bias"),
    (rf"{_PREFIX}layers\.(\d+)\.linear_attn\.norm\.weight", r"layers.\1.attn.norm_weight"),
    (
        rf"{_PREFIX}layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight",
        r"layers.\1.mlp.\2_proj.weight",
    ),
)
_IGNORE: Final = (
    r"model\.visual\..*",
    r"mtp\..*",
    rf"{_PREFIX}layers\.\d+\.self_attn\.rotary_emb\.inv_freq",
)


class Qwen35FullAttention(nn.Module):
    """Full GQA attention with optional Qwen3.5 sigmoid output gating and partial RoPE."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        layer_id: int,
        rotary: RotaryEmbedding,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
        quant_fn: Callable[[str], QuantMethod] | None = None,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.output_gate = config.attn_output_gate
        self.scale = config.head_dim**-0.5
        self.rotary = rotary
        self.mrope_section = config.mrope_section or (11, 11, 10)
        self.mrope_interleaved = config.mrope_interleaved
        prefix = f"layers.{layer_id}.attn"

        def _q(name: str) -> QuantMethod | None:
            return quant_fn(f"{prefix}.{name}") if quant_fn is not None else None

        q_mult = 2 if config.attn_output_gate else 1
        self.q_proj = Linear(
            config.hidden_size,
            q_mult * config.num_attention_heads * config.head_dim,
            bias=config.attention_bias,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=_q("q_proj"),
        )
        self.k_proj = Linear(
            config.hidden_size,
            config.num_kv_heads * config.head_dim,
            bias=config.attention_bias,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=_q("k_proj"),
        )
        self.v_proj = Linear(
            config.hidden_size,
            config.num_kv_heads * config.head_dim,
            bias=config.attention_bias,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=_q("v_proj"),
        )
        self.o_proj = Linear(
            config.num_attention_heads * config.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=_q("o_proj"),
        )
        self.q_norm = RMSNorm(
            config.head_dim,
            eps=config.norm_eps,
            unit_offset=True,
            ops=ops,
            dtype=dtype,
            device=device,
        )
        self.k_norm = RMSNorm(
            config.head_dim,
            eps=config.norm_eps,
            unit_offset=True,
            ops=ops,
            dtype=dtype,
            device=device,
        )
        self._kvcache = ops.kvcache
        self._attention = ops.attention

    def forward(self, hidden: torch.Tensor, context: ForwardContext) -> torch.Tensor:
        rows = hidden.shape[0]
        if rows == 0:
            return hidden
        q_raw = self.q_proj(hidden)
        gate: torch.Tensor | None = None
        if self.output_gate:
            q_part, gate_part = q_raw.reshape(rows, self.num_heads, 2 * self.head_dim).chunk(
                2, dim=-1
            )
            q = q_part.contiguous()
            gate = gate_part.reshape(rows, self.num_heads * self.head_dim)
        else:
            q = q_raw.reshape(rows, self.num_heads, self.head_dim).contiguous()
        k = self.k_proj(hidden).reshape(rows, self.num_kv_heads, self.head_dim).contiguous()
        v = self.v_proj(hidden).reshape(rows, self.num_kv_heads, self.head_dim).contiguous()
        q = self.q_norm(q)
        k = self.k_norm(k)
        meta = context.attention_for(self.layer_id)
        if context.mrope_positions is not None:
            self.rotary.apply_mrope(
                context.mrope_positions,
                q,
                k,
                self.mrope_section,
                interleaved=self.mrope_interleaved,
            )
        elif context.rope_position_offsets is not None:
            self.rotary(meta.positions + context.rope_position_offsets, q, k)
        else:
            self.rotary(meta.positions, q, k, context.rotary_rows.for_layer(self.layer_id))
        attended = torch.empty_like(q)
        if context.sealkv is not None and context.sealkv.has_layer(self.layer_id):
            context.sealkv.store_raw(self.layer_id, k, v)
            context.sealkv.attend(self.layer_id, q, attended, scale=self.scale)
        else:
            buffers = context.buffers(self.layer_id)
            self._kvcache.store(k, v, buffers, meta)
            self._attention.attend(q, buffers, meta, attended, scale=self.scale)
        out = attended.reshape(rows, self.num_heads * self.head_dim)
        if gate is not None:
            out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class Qwen35SparseMLP(MoEBlock):
    """Normalized top-k routed experts plus an independently gated shared expert."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
        prefix: str = "",
        quant_fn: Callable[[str], QuantMethod] | None = None,
    ) -> None:
        super().__init__(
            config.hidden_size,
            config.moe_intermediate_size,
            config.num_experts,
            config.experts_per_token,
            renormalize=True,
            ops=ops,
            dtype=dtype,
            device=device,
        )
        self.shared_expert = GatedMLP(
            config.hidden_size,
            config.shared_expert_intermediate_size,
            activation="silu",
            bias=False,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=quant_fn(f"{prefix}.shared_expert.gate_up_proj") if quant_fn else None,
            down_quant=quant_fn(f"{prefix}.shared_expert.down_proj") if quant_fn else None,
        )
        self.shared_expert_gate = Linear(
            config.hidden_size, 1, bias=False, ops=ops, dtype=dtype, device=device
        )

    def _shared(self, rows: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.shared_expert_gate(rows)) * self.shared_expert(rows)

    def forward(
        self,
        x: torch.Tensor,
        *,
        shared_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        combine_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return super().forward(x, shared_fn=shared_fn or self._shared, combine_fn=combine_fn)

    def forward_fused_post_combine(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        next_norm: RMSNorm,
    ) -> torch.Tensor:
        """Run routed + shared experts and fuse residual + gated shared + next RMSNorm."""
        from ayaka.ops.backends.cuda import kernels as cuda_kernels

        gate_box: list[torch.Tensor] = []
        res_2d = residual.reshape(-1, residual.shape[-1])
        weight_offset = 1.0 if next_norm.unit_offset else 0.0

        def _shared_raw(rows: torch.Tensor) -> torch.Tensor:
            gate_box.append(self.shared_expert_gate(rows))
            return self.shared_expert(rows)

        def _combine(moe_out: torch.Tensor, shared_out: torch.Tensor) -> torch.Tensor:
            gate = gate_box[0]
            if cuda_kernels.post_combine_rmsnorm(
                moe_out,
                shared_out,
                gate,
                res_2d,
                next_norm.weight,
                moe_out,
                eps=next_norm.eps,
                weight_offset=weight_offset,
            ):
                return moe_out
            combined = moe_out + torch.sigmoid(gate) * shared_out
            next_norm.fused_add(combined, res_2d)
            return combined

        return super().forward(x, shared_fn=_shared_raw, combine_fn=_combine)


class Qwen35Block(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_id: int,
        rotary: RotaryEmbedding,
        *,
        ops: OpsBackend,
        dtype: torch.dtype,
        device: torch.device | str | None,
        quant_fn: Callable[[str], QuantMethod] | None = None,
        layer_type_override: str | None = None,
    ) -> None:
        super().__init__()
        kind = (
            layer_type_override
            if layer_type_override is not None
            else (
                config.layer_types[layer_id]
                if layer_id < len(config.layer_types)
                else "full_attention"
            )
        )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.norm_eps,
            unit_offset=True,
            ops=ops,
            dtype=dtype,
            device=device,
        )
        if kind == "linear_attention":
            attn_prefix = f"layers.{layer_id}.attn"
            gdn_qmap: dict[str, QuantMethod | None] | None = (
                {
                    proj: quant_fn(f"{attn_prefix}.{proj}")
                    for proj in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
                }
                if quant_fn is not None
                else None
            )
            self.attn: nn.Module = GatedDeltaNetAttention(
                config.hidden_size,
                config.linear_num_key_heads,
                config.linear_num_value_heads,
                config.linear_key_head_dim,
                config.linear_value_head_dim,
                config.linear_conv_kernel_dim,
                layer_id=layer_id,
                use_qk_l2norm=True,
                norm_eps=config.norm_eps,
                ops=ops,
                dtype=dtype,
                device=device,
                quant_map=gdn_qmap,
            )
        else:
            self.attn = Qwen35FullAttention(
                config,
                layer_id=layer_id,
                rotary=rotary,
                ops=ops,
                dtype=dtype,
                device=device,
                quant_fn=quant_fn,
            )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.norm_eps,
            unit_offset=True,
            ops=ops,
            dtype=dtype,
            device=device,
        )
        self.mlp: nn.Module
        if config.architecture == "Qwen3_5MoeForConditionalGeneration":
            self.mlp = Qwen35SparseMLP(
                config,
                ops=ops,
                dtype=dtype,
                device=device,
                prefix=f"layers.{layer_id}.mlp",
                quant_fn=quant_fn,
            )
            return
        mlp_prefix = f"layers.{layer_id}.mlp"
        gate_up_q = quant_fn(f"{mlp_prefix}.gate_up_proj") if quant_fn is not None else None
        down_q = quant_fn(f"{mlp_prefix}.down_proj") if quant_fn is not None else None
        self.mlp = GatedMLP(
            config.hidden_size,
            config.intermediate_size,
            activation="silu",
            bias=config.mlp_bias,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=gate_up_q,
            down_quant=down_q,
        )

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        context: ForwardContext,
        *,
        pre_normed: bool = False,
        next_norm: RMSNorm | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = x
            h = self.input_layernorm(x)
        elif pre_normed:
            h = x
        else:
            self.input_layernorm.fused_add(x, residual)
            h = x
        h = self.attn(h, context)
        self.post_attention_layernorm.fused_add(h, residual)
        if next_norm is not None and h.is_cuda:
            if isinstance(self.mlp, Qwen35SparseMLP):
                return self.mlp.forward_fused_post_combine(h, residual, next_norm), residual
            mlp_out = self.mlp(h)
            from ayaka.ops.backends.cuda import kernels as cuda_kernels

            weight_offset = 1.0 if next_norm.unit_offset else 0.0
            if cuda_kernels.post_combine_rmsnorm(
                mlp_out,
                None,
                None,
                residual,
                next_norm.weight,
                mlp_out,
                eps=next_norm.eps,
                weight_offset=weight_offset,
            ):
                return mlp_out, residual
            next_norm.fused_add(mlp_out, residual)
            return mlp_out, residual
        return self.mlp(h), residual


class Qwen3_5ForConditionalGeneration(CausalLM):  # noqa: N801 -- matches Hugging Face config architecture name
    """Qwen3.5 hybrid Gated DeltaNet + full attention causal language model."""

    checkpoint_renames: ClassVar[tuple[tuple[str, str], ...]] = _RENAMES
    quantizable: ClassVar[bool] = True
    supported_quants: ClassVar[tuple[str, ...]] = (
        "fp8",
        "compressed-tensors",
        "awq",
        "gptq",
        "mxfp4",
        "nvfp4",
        "lut3",
    )
    per_module_quant: ClassVar[bool] = True

    def __init__(
        self,
        config: ModelConfig,
        *,
        ops: OpsBackend,
        dtype: DType,
        device: torch.device | str | None = None,
        quant: QuantFormat | None = None,
        quant_plan: QuantPlan | None = None,
        host_embedding: bool = False,
    ) -> None:
        effective_plan = (
            quant_plan
            if quant_plan is not None
            else (
                qwen3_5_fp8_plan(quant) if quant is not None and quant.producer == "fp8" else None
            )
        )
        super().__init__(
            config,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=quant,
            quant_plan=effective_plan,
        )
        theta = config.rope_theta
        if theta is None:
            raise ModelLoadError(
                f"{config.architecture} requires rope_theta",
                context={"architecture": config.architecture},
            )
        layer_types = config.layer_types or tuple(
            "full_attention" for _ in range(config.num_layers)
        )
        self._full_layers = tuple(i for i, t in enumerate(layer_types) if t == "full_attention")
        self._linear_layers = tuple(i for i, t in enumerate(layer_types) if t == "linear_attention")
        if self._linear_layers and (
            config.linear_num_key_heads <= 0
            or config.linear_num_value_heads <= 0
            or config.linear_key_head_dim <= 0
            or config.linear_value_head_dim <= 0
            or config.linear_conv_kernel_dim <= 0
        ):
            raise ModelLoadError(
                f"{config.architecture} missing linear-attention geometry fields",
                context={"architecture": config.architecture},
            )

        rotary_dim = max(2, int(config.head_dim * config.partial_rotary_factor))
        if rotary_dim % 2:
            raise ModelLoadError(f"rotary_dim must be even, got {rotary_dim}")
        torch_dtype = dtype.torch_dtype
        self.rotary = RotaryEmbedding(
            rotary_dim,
            max_positions=config.max_position_embeddings,
            theta=theta,
            scaling=config.rope_scaling,
            ops=ops,
            device=device,
        )
        use_host_embed = host_embedding and not config.tie_word_embeddings
        self.embed_tokens = TokenEmbedding(
            config.vocab_size,
            config.hidden_size,
            ops=ops,
            dtype=torch_dtype,
            device=device,
            host_resident=use_host_embed,
        )
        spec = config.vision_spec
        self._spatial_merge = spec.spatial_merge_size if spec is not None else 2
        vision_tower = (
            Qwen3_5VisionTower(config, dtype=torch_dtype, device="meta")
            if config.has_vision
            else None
        )
        self._vision = VisionLifecycle(
            vision_tower,
            spec,
            dtype=torch_dtype,
            device_fn=lambda: self.norm.weight.device,
        )
        qfn = self.quant_method_for if self.quant_plan.producers else None
        self.layers = nn.ModuleList(
            Qwen35Block(
                config,
                layer_id,
                self.rotary,
                ops=ops,
                dtype=torch_dtype,
                device=device,
                quant_fn=qfn,
            )
            for layer_id in range(config.num_layers)
        )
        self.norm = RMSNorm(
            config.hidden_size,
            eps=config.norm_eps,
            unit_offset=True,
            ops=ops,
            dtype=torch_dtype,
            device=device,
        )
        lm_head_q = (
            None
            if config.tie_word_embeddings or not self.quant_plan.producers
            else self.quant_method_for("lm_head")
        )
        self.lm_head = LMHead(
            config.hidden_size,
            config.vocab_size,
            ops=ops,
            dtype=torch_dtype,
            device=device,
            quant=lm_head_q,
        )
        self.tie_weights()

    def weight_roles(self) -> dict[str, WeightRole]:
        """Declare sensitivity and access roles for every Qwen3.5/3.8 parameter group."""
        from ayaka.memory.placement import WeightRole as _WeightRole

        roles: dict[str, WeightRole] = {
            "embed_tokens": _WeightRole.EMBED,
            "lm_head": _WeightRole.LM_HEAD,
        }
        full_set = frozenset(self._full_layers)
        for layer_id in range(self.config.num_layers):
            prefix = f"layers.{layer_id}"
            if layer_id in full_set:
                for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    roles[f"{prefix}.attn.{p}"] = _WeightRole.ATTN
            else:
                roles[f"{prefix}.attn.in_proj_a"] = _WeightRole.GDN_GATE
                roles[f"{prefix}.attn.in_proj_b"] = _WeightRole.GDN_GATE
                roles[f"{prefix}.attn.conv1d_weight"] = _WeightRole.GDN_GATE
                roles[f"{prefix}.attn.a_log"] = _WeightRole.GDN_GATE
                roles[f"{prefix}.attn.dt_bias"] = _WeightRole.GDN_GATE
                roles[f"{prefix}.attn.in_proj_qkv"] = _WeightRole.GDN_PROJ
                roles[f"{prefix}.attn.in_proj_z"] = _WeightRole.GDN_PROJ
                roles[f"{prefix}.attn.out_proj"] = _WeightRole.GDN_PROJ
            roles[f"{prefix}.mlp.gate_up_proj"] = _WeightRole.FFN_GATE_UP
            roles[f"{prefix}.mlp.down_proj"] = _WeightRole.FFN_DOWN
        if self._vision.has_tower:
            roles["visual"] = _WeightRole.VISION
        return roles

    @classmethod
    def weight_mapping(cls, config: ModelConfig, *, load_mtp: bool = False) -> WeightMapping:
        base_ignore = tuple(p for p in _IGNORE if not (load_mtp and p == r"mtp\..*"))
        ignore = (*base_ignore, r"lm_head\.weight") if config.tie_word_embeddings else base_ignore
        return WeightMapping(renames=cls.checkpoint_renames, ignore=ignore)

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.tie_weights(self.embed_tokens)

    def stored_parts(self, name: str) -> tuple[tuple[str, int], ...]:
        if name.endswith(".mlp.gate_up_proj.weight") or ".mlp.gate_up_proj." in name:
            prefix, dot, suffix = name.rpartition(".")
            if dot and prefix.endswith(".mlp.gate_up_proj"):
                base = prefix.removesuffix("gate_up_proj")
                rows = self.config.intermediate_size
                return ((f"{base}gate_proj.{suffix}", rows), (f"{base}up_proj.{suffix}", rows))
        return ()

    def kv_specs(
        self,
        *,
        block_size: int,
        layout: KVLayoutKind,
        codec: str = RAW_CODEC,
        kv_scale: float = 1.0,
    ) -> tuple[KVGroup, ...]:
        layers = self._full_layers
        if not layers:
            return ()
        spec = KVSpec(
            num_layers=len(layers),
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.head_dim,
            block_size=block_size,
            dtype=self.compute_dtype,
            layout=layout,
            codec=codec,
            kv_scale=kv_scale,
        )
        return (KVGroup(layers, spec),)

    def state_spec(self) -> RecurrentStateGroup | None:
        if not self._linear_layers:
            return None
        conv_dim = (
            2 * self.config.linear_num_key_heads * self.config.linear_key_head_dim
            + self.config.linear_num_value_heads * self.config.linear_value_head_dim
        )
        spec = RecurrentStateSpec(
            num_layers=len(self._linear_layers),
            conv_dim=conv_dim,
            conv_kernel_size=self.config.linear_conv_kernel_dim,
            num_v_heads=self.config.linear_num_value_heads,
            key_head_dim=self.config.linear_key_head_dim,
            value_head_dim=self.config.linear_value_head_dim,
            state_dtype=DType.FP32,
            conv_dtype=self.compute_dtype,
        )
        return RecurrentStateGroup(self._linear_layers, spec)

    def decoder_blocks(self) -> tuple[Qwen35Block, ...]:
        """Typed sequential blocks for piecewise CUDA Graph segment capture."""
        blocks = tuple(layer for layer in self.layers if isinstance(layer, Qwen35Block))
        if len(blocks) != len(self.layers):
            raise ValueError("unexpected Qwen3.5 decoder block")
        return blocks

    def forward(self, token_ids: torch.Tensor, context: ForwardContext) -> torch.Tensor:
        x = (
            context.input_embeds
            if context.input_embeds is not None
            else self.embed_tokens(token_ids)
        )
        residual: torch.Tensor | None = None
        on_layer_end = context.on_layer_end
        if on_layer_end is None:
            use_post_combine = False
            if x.is_cuda and len(self.layers) > 0:
                from ayaka.ops.backends.cuda import kernels as cuda_kernels

                use_post_combine = cuda_kernels.has_post_combine_rmsnorm()
            if use_post_combine:
                n_layers = len(self.layers)
                for idx, layer in enumerate(self.layers):
                    if isinstance(layer, Qwen35Block):
                        nxt = self.layers[idx + 1] if idx + 1 < n_layers else None
                        next_norm = (
                            nxt.input_layernorm if isinstance(nxt, Qwen35Block) else self.norm
                        )
                        x, residual = layer(
                            x,
                            residual,
                            context,
                            pre_normed=idx > 0,
                            next_norm=next_norm,
                        )
                    else:
                        x, residual = layer(x, residual, context)
                return x
            for layer in self.layers:
                x, residual = layer(x, residual, context)
        else:
            for layer_idx, layer in enumerate(self.layers):
                x, residual = layer(x, residual, context)
                on_layer_end(layer_idx, x, residual)
        if residual is None:
            return self.norm(x)
        self.norm.fused_add(x, residual)
        return x

    def compute_logits(self, hidden_rows: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_rows)

    def plain_head_weight(self) -> torch.Tensor | None:
        return self.lm_head.plain_weight()

    def pruned_head_descriptor(self) -> PrunedHeadDescriptor | None:
        return self.lm_head.pruned_descriptor()

    def has_vision_tower(self) -> bool:
        return self._vision.has_tower

    def uses_multimodal_decode_offsets(self) -> bool:
        return self._vision.has_tower

    def vision_loaded(self) -> bool:
        return self._vision.is_loaded

    def vision_weight_bytes(self) -> int:
        return self._vision.weight_bytes()

    def vision_activation_bytes(self) -> int:
        return self._vision.activation_bytes()

    def attach_vision_source(self, directory: Path, *, lazy: bool) -> None:
        self._vision.attach(directory, lazy=lazy)

    def ensure_vision_loaded(self) -> None:
        self._vision.ensure_loaded()

    def release_vision(self) -> None:
        self._vision.release()

    def encode_images(self, images: Sequence[ImageInput]) -> tuple[torch.Tensor, ...]:
        return self._vision.encode(images)

    def embed_input_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(token_ids)

    def multimodal_position_ids(
        self,
        prompt_lengths: Sequence[int],
        spans: Sequence[Sequence[ImageSpan]],
        starts: Sequence[int],
        rows: Sequence[int],
        *,
        is_prefill: bool,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if is_prefill:
            chunks = [
                _qwen3_5_positions(prompt_len, req_spans, self._spatial_merge, device)[
                    :, start : start + count
                ]
                for prompt_len, req_spans, start, count in zip(
                    prompt_lengths, spans, starts, rows, strict=True
                )
            ]
            return torch.cat(chunks, dim=1), None
        offsets: list[int] = []
        for prompt_len, req_spans, count in zip(prompt_lengths, spans, rows, strict=True):
            delta = _qwen3_5_delta(prompt_len, req_spans, self._spatial_merge)
            offsets.extend([delta] * count)
        if not any(offsets):
            return None, None
        return None, torch.tensor(offsets, dtype=torch.int64, device=device)

    def _check_part_pattern(self, name: str) -> bool:
        return bool(re.fullmatch(r"layers\.\d+\.mlp\.gate_up_proj\.(weight|bias)", name))


class Qwen3_5MoeForConditionalGeneration(Qwen3_5ForConditionalGeneration):  # noqa: N801
    """Text-only hybrid decoder supporting both split 2D and stacked 3D expert checkpoints."""

    per_module_quant: ClassVar[bool] = False  # it derives its own plan from the FP8 recipe
    checkpoint_renames: ClassVar[tuple[tuple[str, str], ...]] = (
        *_RENAMES,
        (
            rf"{_PREFIX}layers\.(\d+)\.mlp\.(gate|shared_expert_gate)\.weight",
            r"layers.\1.mlp.\2.weight",
        ),
        (
            rf"{_PREFIX}layers\.(\d+)\.mlp\.(experts\.\d+|shared_expert)\.(gate|up|down)_proj\.weight",
            r"layers.\1.mlp.\2.\3_proj.weight",
        ),
        (
            rf"{_PREFIX}layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:\.weight)?",
            r"layers.\1.mlp.experts.\2",
        ),
        (
            rf"{_PREFIX}layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:\.weight)?_scale(?:_inv)?",
            r"layers.\1.mlp.experts.\2_scale",
        ),
    )

    def __init__(
        self,
        config: ModelConfig,
        *,
        ops: OpsBackend,
        dtype: DType,
        device: torch.device | str | None = None,
        quant: QuantFormat | None = None,
        quant_plan: QuantPlan | None = None,
        host_embedding: bool = False,
    ) -> None:
        if not config.is_moe or config.dense_layers or not config.shared_expert_intermediate_size:
            raise ModelLoadError("Qwen3.5 MoE requires routed and shared experts in every layer")
        if quant is not None and not (
            (
                quant.weight_dtype is DType.FP8_E4M3
                and (quant.block == (128, 128) or quant.scale_layout in ("channel", "tensor"))
            )
            or quant.is_w4a16
            or quant.producer in ("mxfp4", "nvfp4")
        ):
            raise ModelLoadError(
                f"Qwen3.5 MoE does not support {quant.name}; expected unquantized, "
                "FP8 (block-128 or channel), INT4 W4A16, MXFP4, or NVFP4"
            )
        super().__init__(
            config,
            ops=ops,
            dtype=dtype,
            device=device,
            quant=quant,
            quant_plan=quant_plan or qwen3_5_fp8_plan(quant),
            host_embedding=host_embedding,
        )
        self._pending: dict[str, torch.Tensor] = {}
        self._pending_lock = threading.Lock()
        self._stacked_experts: bool = False

    def adapt_checkpoint_specs(
        self, checkpoint_names: Collection[str], mapping: WeightMapping
    ) -> None:
        """Select stacked 3D or per-expert 2D specs from the checkpoint header."""
        has_stacked = False
        has_split = False
        for raw_name in checkpoint_names:
            target = mapping.target(raw_name)
            if target is None or ".mlp.experts." not in target:
                continue
            if target.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                has_stacked = True
            elif re.search(r"\.mlp\.experts\.\d+\.(?:gate|up|down)_proj\.weight$", target):
                has_split = True
        if has_stacked and has_split:
            raise ModelLoadError(
                "checkpoint mixes stacked 3D and per-expert 2D MoE weight layouts",
                context={"architecture": self.config.architecture},
            )
        self._stacked_experts = has_stacked
        self._parts = None

    def _stacked_expert_shape(self, name: str) -> tuple[int, int, int] | None:
        count = self.config.num_experts
        if name.endswith(".mlp.experts.gate_up_proj"):
            return (count, 2 * self.config.moe_intermediate_size, self.config.hidden_size)
        if name.endswith(".mlp.experts.down_proj"):
            return (count, self.config.hidden_size, self.config.moe_intermediate_size)
        return None

    def checkpoint_specs(self) -> list[TensorSpec]:
        specs = super().checkpoint_specs()
        result: list[TensorSpec] = []
        for spec in specs:
            stacked_shape = self._stacked_expert_shape(spec.name) if self._stacked_experts else None
            if stacked_shape is not None:
                count, rows, cols = stacked_shape
                if self.quant_format is None:
                    result.append(TensorSpec(spec.name, stacked_shape, spec.dtype))
                else:
                    result.append(TensorSpec(spec.name, stacked_shape, DType.FP8_E4M3))
                    result.append(
                        TensorSpec(
                            spec.name + "_scale",
                            (count, (rows + 127) // 128, (cols + 127) // 128),
                            DType.FP32,
                        )
                    )
                continue
            if self.quant_format is None or ".mlp.experts." not in spec.name:
                result.append(spec)
                continue
            rows, cols = spec.shape
            result.append(TensorSpec(spec.name, spec.shape, DType.FP8_E4M3))
            result.append(
                TensorSpec(
                    spec.name + "_scale", ((rows + 127) // 128, (cols + 127) // 128), DType.FP32
                )
            )
        return result

    def _load_stacked_expert(self, name: str, tensor: torch.Tensor) -> None:
        is_scale = name.endswith("_scale")
        weight_name = name.removesuffix("_scale")
        expected_w = self._stacked_expert_shape(weight_name)
        if expected_w is None:
            raise ModelLoadError(f"unknown stacked expert tensor {name}")
        count, rows, cols = expected_w
        expected_s = (count, (rows + 127) // 128, (cols + 127) // 128)
        expected = expected_s if is_scale else expected_w
        if tuple(tensor.shape) != expected:
            raise ModelLoadError(
                f"{name} expected stacked shape {list(expected)}, got {list(tensor.shape)}",
                context={"parameter": weight_name},
            )
        if self.quant_format is None:
            if is_scale:
                raise ModelLoadError(f"unexpected scale tensor {name} for unquantized MoE model")
            self.write_rows(weight_name, 0, tensor.reshape(count * rows, cols))
            return
        if self.weight_store is not None:
            store_name = (
                (
                    weight_name.removesuffix("_proj") + "_scale"
                    if weight_name.endswith("_proj")
                    else name
                )
                if is_scale
                else weight_name
            )
            if self.weight_store.holds(store_name):
                flat = (
                    tensor.reshape(count * expected_s[1], expected_s[2])
                    if is_scale
                    else tensor.reshape(count * rows, cols)
                )
                self.weight_store.write_rows(store_name, 0, flat)
                return
        owner = self.get_submodule(weight_name.rsplit(".", 1)[0])
        if hasattr(owner, "gate_up_scale"):
            if is_scale:
                scale: torch.Tensor = getattr(
                    owner,
                    "gate_up_scale" if weight_name.endswith("gate_up_proj") else "down_scale",
                )
                scale.copy_(tensor.reshape(count * expected_s[1], expected_s[2]))
            else:
                self.get_parameter(weight_name).copy_(tensor.reshape(count * rows, cols))
            return
        # Resident FP8 experts dequantize in bounded per-expert slices to keep peak RAM low.
        with self._pending_lock:
            other = self._pending.pop(weight_name, None)
            if other is None:
                self._pending[weight_name] = tensor.clone()
                return
        weight, scales = (other, tensor) if is_scale else (tensor, other)
        parameter = self.get_parameter(weight_name)
        for expert in range(count):
            w_e = weight[expert].float()
            s_e = scales[expert].float().repeat_interleave(128, 0).repeat_interleave(128, 1)
            start = expert * rows
            parameter[start : start + rows].copy_(w_e * s_e[:rows, :cols])

    def row_target(self, name: str) -> tuple[str, int, int] | None:
        weight_name = name.removesuffix("_scale")
        if ".mlp.experts." not in name:
            return super().row_target(name)
        if self._stacked_experts and self._stacked_expert_shape(weight_name) is not None:
            fused, start = weight_name, 0
        else:
            target = self._part_target(weight_name)
            if target is None:
                return None
            fused, start, _ = target
        width = int(self.get_parameter(fused).shape[1])
        if self.quant_format is None:
            return fused, start, width
        # In 8 bits the rows are copied as they are only where the scales have rows of their own.
        if name != weight_name:
            fused = fused.removesuffix("_proj") + "_scale"
            start, width = start // 128, width // 128
        store = self.weight_store
        return (fused, start, width) if store is not None and store.holds(fused) else None

    def load_weight(self, name: str, tensor: torch.Tensor) -> None:
        weight_name = name.removesuffix("_scale")
        if self._stacked_expert_shape(weight_name) is not None and (
            tensor.ndim == 3 or self._stacked_experts
        ):
            self._load_stacked_expert(name, tensor)
            return
        if self.quant_format is None or ".mlp.experts." not in name:
            super().load_weight(name, tensor)
            return
        target = self._part_target(weight_name)
        if target is None:
            raise ModelLoadError(f"unknown expert projection {weight_name}")
        fused, start, rows = target
        if self.weight_store is not None:
            is_scale = name != weight_name
            store_name = fused.removesuffix("_proj") + "_scale" if is_scale else fused
            if self.weight_store.holds(store_name):
                self.weight_store.write_rows(
                    store_name, start // 128 if is_scale else start, tensor
                )
                return
        owner = self.get_submodule(fused.rsplit(".", 1)[0])
        if hasattr(owner, "gate_up_scale"):
            if name != weight_name:
                scale: torch.Tensor = getattr(
                    owner, "gate_up_scale" if fused.endswith("gate_up_proj") else "down_scale"
                )
                scale[start // 128 : (start + rows) // 128].copy_(tensor)
            else:
                super().load_weight(name, tensor)
            return
        # Resident experts are held in the compute dtype. The two tensors may live in different
        # shards. Never retain an mmap view.
        with self._pending_lock:
            other = self._pending.pop(weight_name, None)
            if other is None:
                self._pending[weight_name] = tensor.clone()
                return
        weight, scales = (tensor, other) if name == weight_name else (other, tensor)
        rows, cols = weight.shape
        expanded = scales.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
        super().load_weight(weight_name, weight.float() * expanded[:rows, :cols])

    def stored_parts(self, name: str) -> tuple[tuple[str, int], ...]:
        base, fused, parameter = name.rpartition(".mlp.shared_expert.gate_up_proj.")
        if fused:
            base += ".mlp.shared_expert."
            width = self.config.shared_expert_intermediate_size
            return ((f"{base}gate_proj.{parameter}", width), (f"{base}up_proj.{parameter}", width))
        if self._stacked_experts and self._stacked_expert_shape(name) is not None:
            return ()
        return expert_parts(self.config, name) or super().stored_parts(name)


def qwen3_5_fp8_plan(quant: QuantFormat | None) -> QuantPlan | None:
    """Block FP8 for every projection the checkpoint stores so; the head and the gates are not."""
    if quant is None:
        return None
    from ayaka.weights.quant_plan import ModuleQuantRule, QuantPlan

    return QuantPlan(
        default=quant,
        rules=(ModuleQuantRule(r"lm_head", None), ModuleQuantRule(r".*\.in_proj_[ab]", None)),
    )


def _qwen3_5_delta(prompt_len: int, spans: Sequence[ImageSpan], merge: int) -> int:
    pos = 0
    cursor = 0
    for span in spans:
        pos += span.token_offset - cursor
        _, gh, gw = span.grid_thw
        pos += max(gh // merge, gw // merge)
        cursor = span.token_offset + span.token_count
    pos += prompt_len - cursor
    return pos - prompt_len


def _qwen3_5_positions(
    prompt_len: int, spans: Sequence[ImageSpan], merge: int, device: torch.device
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    pos = 0
    cursor = 0
    for span in spans:
        if span.token_offset > cursor:
            text_len = span.token_offset - cursor
            parts.append(
                torch.arange(text_len, dtype=torch.int64, device=device).view(1, -1).expand(3, -1)
                + pos
            )
            pos += text_len
        gt, gh, gw = span.grid_thw
        lt, lh, lw = max(gt, 1), gh // merge, gw // merge
        tg, hg, wg = torch.meshgrid(
            torch.arange(lt, dtype=torch.int64, device=device) + pos,
            torch.arange(lh, dtype=torch.int64, device=device) + pos,
            torch.arange(lw, dtype=torch.int64, device=device) + pos,
            indexing="ij",
        )
        parts.append(torch.stack((tg, hg, wg), dim=0).reshape(3, -1))
        pos += max(lh, lw)
        cursor = span.token_offset + span.token_count
    if prompt_len > cursor:
        text_len = prompt_len - cursor
        parts.append(
            torch.arange(text_len, dtype=torch.int64, device=device).view(1, -1).expand(3, -1) + pos
        )
    return (
        torch.cat(parts, dim=1) if parts else torch.empty((3, 0), dtype=torch.int64, device=device)
    )
