"""Native Multi-Token Prediction (MTP) drafter layer for Qwen3.5 / Qwen3.6 / Qwen3.8 models.

Matches the official Hugging Face ``mtp.*`` checkpoint schema and vLLM's
``Qwen3_5MultiTokenPredictor`` mathematics:

1. Unit-offset RMSNorm (``1 + weight``) applied independently to token embeddings
   (``mtp.pre_fc_norm_embedding``) and target hidden states (``mtp.pre_fc_norm_hidden``).
2. Concatenation in **embedding-first** order ``cat([norm_embed, norm_hidden], dim=-1)``,
   projected ``2H -> H`` by ``mtp.fc`` (bias-free).
3. One full-attention ``Qwen3.5`` decoder block (``mtp.layers.{idx}``) with gated query
   projection, unit-offset QK-norm, partial RoPE, and either dense ``GatedMLP`` (Qwen3.5/3.8-27B)
   or ``_SparseMLP`` (Qwen3.5/3.6-35B-A3B MoE).
4. Final unit-offset RMSNorm (``mtp.norm``) fused with the block residual.

For MoE checkpoints running with :class:`~ayaka.memory.expert_pool.PagedExpertPool`, the MTP
layer's routed experts are materialized directly in host RAM and attached to the shared paged
pool as ``layer_id = config.num_layers``, keeping MTP's VRAM footprint to ~25-50 MiB instead of
~768-1,536 MiB.
"""

from __future__ import annotations

import contextlib
import warnings
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import torch
from torch import nn

from ayaka.core.errors import ModelLoadError
from ayaka.layers.ffn.dense import GatedMLP
from ayaka.layers.ffn.moe import MoEBlock
from ayaka.layers.linear import Linear
from ayaka.layers.norm import RMSNorm
from ayaka.layers.quantization.method import quant_method
from ayaka.models.qwen3_5 import (
    Qwen35Block,
    Qwen35FullAttention,
    Qwen35SparseMLP,
    qwen3_5_fp8_plan,
)
from ayaka.utils.dtypes import DType
from ayaka.utils.torch_memory import empty_host_tensor
from ayaka.weights.manifest import WeightManifest
from ayaka.weights.safetensors import SafetensorsFile

if TYPE_CHECKING:
    from ayaka.configs.model import ModelConfig
    from ayaka.layers.context import ForwardContext
    from ayaka.layers.quantization.method import QuantMethod
    from ayaka.layers.rope import RotaryEmbedding
    from ayaka.memory.expert_pool import PagedExpertPool
    from ayaka.ops.backend import OpsBackend
    from ayaka.weights.quant import QuantFormat
    from ayaka.weights.tensor import TensorRef

__all__ = [
    "Qwen3_5MTPLayer",
    "describe_qwen3_5_mtp_bytes",
    "is_qwen3_5_architecture",
    "load_qwen3_5_mtp_layer",
]

_QWEN35_ARCHS: Final[frozenset[str]] = frozenset(
    {"Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"}
)
_UNWRITABLE: Final = "The given buffer is not writable"


def is_qwen3_5_architecture(architecture: str) -> bool:
    """Whether ``architecture`` uses the Qwen3.5/3.6/3.8 native ``mtp.*`` schema."""
    return architecture in _QWEN35_ARCHS


class Qwen3_5MTPLayer(nn.Module):  # noqa: N801 -- matches Hugging Face config architecture name
    """One native Qwen3.5 / Qwen3.6 / Qwen3.8 multi-token-prediction block."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        rotary: RotaryEmbedding,
        ops: OpsBackend,
        dtype: DType,
        device: torch.device | str | None = None,
        layer_id: int | None = None,
        quant: QuantFormat | None = None,
    ) -> None:
        super().__init__()
        hidden = config.hidden_size
        torch_dtype = dtype.torch_dtype
        kv_layer = config.num_layers if layer_id is None else layer_id
        self.layer_id = kv_layer

        self.pre_fc_norm_embedding = RMSNorm(
            hidden, eps=config.norm_eps, unit_offset=True, ops=ops, dtype=torch_dtype, device=device
        )
        self.pre_fc_norm_hidden = RMSNorm(
            hidden, eps=config.norm_eps, unit_offset=True, ops=ops, dtype=torch_dtype, device=device
        )
        self.fc = Linear(2 * hidden, hidden, bias=False, ops=ops, dtype=torch_dtype, device=device)
        plan = qwen3_5_fp8_plan(quant) if quant is not None else None

        def _quant_for(name: str) -> QuantMethod:
            return quant_method(plan.format_for(name) if plan is not None else None)

        self.layer = Qwen35Block(
            config,
            layer_id=kv_layer,
            rotary=rotary,
            ops=ops,
            dtype=torch_dtype,
            device=device,
            quant_fn=_quant_for if plan is not None else None,
            layer_type_override="full_attention",
        )
        self.norm = RMSNorm(
            hidden, eps=config.norm_eps, unit_offset=True, ops=ops, dtype=torch_dtype, device=device
        )

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        context: ForwardContext,
    ) -> torch.Tensor:
        """Predict next-step hidden states from ``(embed(token[t+1]), hidden_states[t])``."""
        emb = self.pre_fc_norm_embedding(input_embeds)
        hid = self.pre_fc_norm_hidden(hidden_states)
        x = self.fc(torch.cat([emb, hid], dim=-1))
        out, residual = self.layer(x, None, context)
        self.norm.fused_add(out, residual)
        return out


def describe_qwen3_5_mtp_bytes(
    config: ModelConfig,
    *,
    dtype: DType,
    quant: QuantFormat | None = None,
    offload_experts: bool = False,
) -> int:
    """Device VRAM bytes required by one ``Qwen3_5MTPLayer`` weight set."""
    hidden = config.hidden_size
    q_rows = config.num_attention_heads * config.head_dim
    q_proj_rows = 2 * q_rows if config.attn_output_gate else q_rows
    kv_rows = config.num_kv_heads * config.head_dim
    fp8_dense = quant is not None and quant.producer == "fp8"
    w_dtype = DType.FP8_E4M3 if fp8_dense else dtype

    # Norms + QK-norm + mtp.fc stay in compute dtype.
    norm_and_fc = dtype.nbytes(5 * hidden + 2 * config.head_dim + 2 * hidden * hidden)
    attn_bytes = w_dtype.nbytes(q_proj_rows * hidden + 2 * kv_rows * hidden + hidden * q_rows)
    if config.architecture == "Qwen3_5MoeForConditionalGeneration":
        shared_inner = config.shared_expert_intermediate_size
        shared_bytes = w_dtype.nbytes(3 * shared_inner * hidden)
        router_bytes = dtype.nbytes(config.num_experts * hidden + hidden)
        expert_bytes = (
            0
            if offload_experts
            else w_dtype.nbytes(config.num_experts * 3 * config.moe_intermediate_size * hidden)
        )
        return norm_and_fc + attn_bytes + shared_bytes + router_bytes + expert_bytes
    dense_mlp = w_dtype.nbytes(3 * config.intermediate_size * hidden)
    return norm_and_fc + attn_bytes + dense_mlp


def _read_tensor(file: SafetensorsFile, ref: TensorRef) -> torch.Tensor:
    stored = cast("torch.dtype", ref.dtype.torch_dtype)
    view = file.read(ref.name)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_UNWRITABLE, category=UserWarning)
        return torch.frombuffer(view, dtype=stored).reshape(ref.shape).clone()


def _copy_tensor_to(dst: torch.Tensor, src: torch.Tensor) -> None:
    if dst.dtype == src.dtype:
        dst.copy_(src)
    else:
        dst.copy_(src.to(dtype=dst.dtype))


def _dequant_fp8_128(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, cols = weight.shape
    expanded = scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return weight.float() * expanded[:rows, :cols]


def _build_mtp_manifest(root: Path) -> WeightManifest:
    """Read checkpoint headers, including an optional standalone ``mtp.safetensors`` file."""
    base = WeightManifest.from_directory(root)
    if any(k.startswith("mtp.") for k in base):
        return base
    standalone = root / "mtp.safetensors"
    if standalone.is_file():
        file = SafetensorsFile(standalone)
        try:
            return WeightManifest(root, file.tensors.values())
        finally:
            file.close()
    return base


def _relocate_mtp_experts_to_host(
    layer: Qwen3_5MTPLayer,
    *,
    fp8_experts: bool,
    pin_host: bool,
) -> None:
    """Materialize MTP MoE routed experts directly in host RAM for shared PagedExpertPool."""
    mlp = layer.layer.mlp
    if not isinstance(mlp, MoEBlock):
        return
    exp = mlp.experts
    w_dtype = torch.float8_e4m3fn if fp8_experts else exp.gate_up_proj.dtype
    gu_host, _ = empty_host_tensor(
        tuple(exp.gate_up_proj.shape), w_dtype, pinned=pin_host, allow_pageable=True
    )
    dn_host, _ = empty_host_tensor(
        tuple(exp.down_proj.shape), w_dtype, pinned=pin_host, allow_pageable=True
    )
    exp.gate_up_proj = nn.Parameter(gu_host, requires_grad=False)
    exp.down_proj = nn.Parameter(dn_host, requires_grad=False)
    if fp8_experts:
        gu_s, _ = empty_host_tensor(
            (gu_host.shape[0] // 128, gu_host.shape[1] // 128),
            torch.float32,
            pinned=pin_host,
            allow_pageable=True,
        )
        dn_s, _ = empty_host_tensor(
            (dn_host.shape[0] // 128, dn_host.shape[1] // 128),
            torch.float32,
            pinned=pin_host,
            allow_pageable=True,
        )
        exp.register_buffer("gate_up_scale", gu_s)
        exp.register_buffer("down_scale", dn_s)


def load_qwen3_5_mtp_layer(
    directory: str | Path,
    config: ModelConfig,
    *,
    rotary: RotaryEmbedding,
    ops: OpsBackend,
    dtype: DType,
    device: torch.device | str | None = None,
    layer_id: int | None = None,
    mtp_index: int = 0,
    quant: QuantFormat | None = None,
    offload_experts_to_cpu: bool = False,
    paged_pool: PagedExpertPool | None = None,
    paged_pool_layer_id: int | None = None,
) -> Qwen3_5MTPLayer:
    """Build a :class:`Qwen3_5MTPLayer` and stream its ``mtp.*`` tensors from ``directory``.

    Supports dense Qwen3.5/3.8, split-2D and stacked-3D MoE Qwen3.5/3.6, unquantized floats,
    and FP8 128x128 block-quantized checkpoints. When ``paged_pool`` is provided on a MoE model,
    routed experts stay in host RAM and attach to ``paged_pool`` at ``layer_id``.
    """
    if config.num_nextn_predict_layers <= mtp_index:
        raise ModelLoadError(
            f"{config.architecture} checkpoint has {config.num_nextn_predict_layers} MTP "
            f"layer(s); cannot load mtp_index={mtp_index}",
            context={"architecture": config.architecture, "mtp_index": mtp_index},
        )
    root = Path(directory)
    manifest = _build_mtp_manifest(root)
    prefix = f"mtp.layers.{mtp_index}."
    scale_suffix = (
        f".{quant.scale_name}"
        if (quant is not None and quant.producer == "fp8")
        else ".weight_scale_inv"
    )
    has_fp8_mtp = (
        quant is not None
        and quant.producer == "fp8"
        and quant.block == (128, 128)
        and f"{prefix}self_attn.q_proj{scale_suffix}" in manifest
    )
    eff_quant = quant if has_fp8_mtp else None
    dev = torch.device("cpu" if device is None else device)
    is_moe = config.architecture == "Qwen3_5MoeForConditionalGeneration"
    host_experts = is_moe and (offload_experts_to_cpu or paged_pool is not None)
    fp8_host_experts = host_experts and has_fp8_mtp

    # Build on meta first when offloading MoE experts so we never spike GPU VRAM with 768+ MiB!
    init_device: torch.device | str = "meta" if host_experts else dev
    layer = Qwen3_5MTPLayer(
        config,
        rotary=rotary,
        ops=ops,
        dtype=dtype,
        device=init_device,
        layer_id=layer_id,
        quant=eff_quant,
    )
    if host_experts:
        # Materialize non-expert parameters on target device, experts directly on host RAM.
        mlp = layer.layer.mlp
        expert_param_ids: set[int] = (
            {id(p) for p in mlp.experts.parameters()} if isinstance(mlp, MoEBlock) else set()
        )
        for mod in layer.modules():
            for pname, param in list(mod.named_parameters(recurse=False)):
                if param.device.type != "meta" or id(param) in expert_param_ids:
                    continue
                mod.register_parameter(
                    pname, nn.Parameter(torch.empty_like(param, device=dev), requires_grad=False)
                )
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf.device.type != "meta":
                    continue
                mod.register_buffer(bname, torch.empty_like(buf, device=dev))
        _relocate_mtp_experts_to_host(
            layer,
            fp8_experts=fp8_host_experts,
            pin_host=(dev.type == "cuda"),
        )

    attn = layer.layer.attn
    if not isinstance(attn, Qwen35FullAttention):
        raise ModelLoadError("Qwen3.5 MTP layer must use full attention")

    # Map checkpoint tensor names -> destination tensor slices (with optional FP8 scale pairs).
    direct_targets: dict[str, torch.Tensor] = {
        "mtp.pre_fc_norm_embedding.weight": layer.pre_fc_norm_embedding.weight,
        "mtp.pre_fc_norm_hidden.weight": layer.pre_fc_norm_hidden.weight,
        "mtp.fc.weight": layer.fc.weight,
        "mtp.norm.weight": layer.norm.weight,
        f"{prefix}input_layernorm.weight": layer.layer.input_layernorm.weight,
        f"{prefix}post_attention_layernorm.weight": layer.layer.post_attention_layernorm.weight,
        f"{prefix}self_attn.q_norm.weight": attn.q_norm.weight,
        f"{prefix}self_attn.k_norm.weight": attn.k_norm.weight,
        f"{prefix}self_attn.q_proj.weight": attn.q_proj.weight,
        f"{prefix}self_attn.k_proj.weight": attn.k_proj.weight,
        f"{prefix}self_attn.v_proj.weight": attn.v_proj.weight,
        f"{prefix}self_attn.o_proj.weight": attn.o_proj.weight,
    }
    if has_fp8_mtp:
        for proj_name, proj_mod in (
            ("q_proj", attn.q_proj),
            ("k_proj", attn.k_proj),
            ("v_proj", attn.v_proj),
            ("o_proj", attn.o_proj),
        ):
            if proj_mod.weight_scale is not None:
                direct_targets[f"{prefix}self_attn.{proj_name}{scale_suffix}"] = (
                    proj_mod.weight_scale
                )

    mlp_mod = layer.layer.mlp
    stacked_experts = False
    if is_moe and isinstance(mlp_mod, Qwen35SparseMLP):
        sh_exp = mlp_mod.shared_expert
        sh_gate = mlp_mod.shared_expert_gate
        sh_inner = config.shared_expert_intermediate_size
        direct_targets[f"{prefix}mlp.gate.weight"] = mlp_mod.gate.weight
        direct_targets[f"{prefix}mlp.shared_expert_gate.weight"] = sh_gate.weight
        direct_targets[f"{prefix}mlp.shared_expert.gate_proj.weight"] = sh_exp.gate_up_proj.weight[
            :sh_inner
        ]
        direct_targets[f"{prefix}mlp.shared_expert.up_proj.weight"] = sh_exp.gate_up_proj.weight[
            sh_inner:
        ]
        direct_targets[f"{prefix}mlp.shared_expert.down_proj.weight"] = sh_exp.down_proj.weight
        if has_fp8_mtp:
            sh_gu_s = sh_exp.gate_up_proj.weight_scale
            sh_dn_s = sh_exp.down_proj.weight_scale
            if sh_gu_s is not None and sh_dn_s is not None:
                sb = sh_inner // 128
                direct_targets[f"{prefix}mlp.shared_expert.gate_proj{scale_suffix}"] = sh_gu_s[:sb]
                direct_targets[f"{prefix}mlp.shared_expert.up_proj{scale_suffix}"] = sh_gu_s[sb:]
                direct_targets[f"{prefix}mlp.shared_expert.down_proj{scale_suffix}"] = sh_dn_s
        stacked_experts = f"{prefix}mlp.experts.gate_up_proj" in manifest
    elif isinstance(mlp_mod, GatedMLP):
        inner = config.intermediate_size
        gu_p = mlp_mod.gate_up_proj
        dn_p = mlp_mod.down_proj
        direct_targets[f"{prefix}mlp.gate_proj.weight"] = gu_p.weight[:inner]
        direct_targets[f"{prefix}mlp.up_proj.weight"] = gu_p.weight[inner:]
        direct_targets[f"{prefix}mlp.down_proj.weight"] = dn_p.weight
        if has_fp8_mtp and gu_p.weight_scale is not None and dn_p.weight_scale is not None:
            sb = inner // 128
            direct_targets[f"{prefix}mlp.gate_proj{scale_suffix}"] = gu_p.weight_scale[:sb]
            direct_targets[f"{prefix}mlp.up_proj{scale_suffix}"] = gu_p.weight_scale[sb:]
            direct_targets[f"{prefix}mlp.down_proj{scale_suffix}"] = dn_p.weight_scale

    # Collect expert tensors separately (split-2D or stacked-3D, optional FP8 scales).
    expert_keys: list[str] = []
    if is_moe:
        if stacked_experts:
            for base_k in (f"{prefix}mlp.experts.gate_up_proj", f"{prefix}mlp.experts.down_proj"):
                expert_keys.append(base_k)
                if has_fp8_mtp:
                    expert_keys.append(f"{base_k}_scale_inv")
        else:
            for e_idx in range(config.num_experts):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    wk = f"{prefix}mlp.experts.{e_idx}.{proj}.weight"
                    expert_keys.append(wk)
                    if has_fp8_mtp:
                        expert_keys.append(f"{prefix}mlp.experts.{e_idx}.{proj}{scale_suffix}")

    required_names = list(direct_targets) + expert_keys
    missing = [name for name in required_names if name not in manifest]
    if missing:
        raise ModelLoadError(
            f"{root}: missing Qwen3.5 MTP weight tensor(s) ({len(missing)}): "
            f"{', '.join(missing[:6])}",
            context={"missing": missing},
        )

    # Stream all required MTP tensors in shard/offset order.
    refs = [(name, manifest[name]) for name in required_names]
    refs.sort(key=lambda item: (str(item[1].path), item[1].offset))
    pending_fp8: dict[str, torch.Tensor] = {}

    def _load_expert_tensor(name: str, tensor: torch.Tensor) -> None:
        if not isinstance(mlp_mod, MoEBlock):
            return
        exp = mlp_mod.experts
        inner_e = config.moe_intermediate_size
        hidden_e = config.hidden_size
        if stacked_experts:
            is_s = name.endswith("_scale_inv")
            is_gu = "gate_up_proj" in name
            base_id = "stacked_gu" if is_gu else "stacked_dn"
            if fp8_host_experts:
                if is_s:
                    s_buf = exp.get_buffer("gate_up_scale" if is_gu else "down_scale")
                    s_buf.copy_(tensor.reshape(s_buf.shape))
                else:
                    dst = exp.gate_up_proj if is_gu else exp.down_proj
                    dst.copy_(tensor.reshape(dst.shape))
                return
            if not has_fp8_mtp:
                dst = exp.gate_up_proj if is_gu else exp.down_proj
                _copy_tensor_to(dst, tensor.reshape(dst.shape))
                return
            other = pending_fp8.pop(base_id, None)
            if other is None:
                pending_fp8[base_id] = tensor
                return
            w3, s3 = (other, tensor) if is_s else (tensor, other)
            dst = exp.gate_up_proj if is_gu else exp.down_proj
            rows_e = 2 * inner_e if is_gu else hidden_e
            for e_i in range(config.num_experts):
                _copy_tensor_to(
                    dst[e_i * rows_e : (e_i + 1) * rows_e],
                    _dequant_fp8_128(w3[e_i], s3[e_i]),
                )
            return

        # Split-2D expert: mtp.layers.0.mlp.experts.{e}.{gate|up|down}_proj.{weight|scale}
        tail = name.removeprefix(f"{prefix}mlp.experts.")
        e_str, proj_name, leaf = tail.split(".", 2)
        e_i = int(e_str)
        is_s = leaf != "weight"
        if proj_name == "gate_proj":
            dst_w = exp.gate_up_proj[e_i * 2 * inner_e : e_i * 2 * inner_e + inner_e]
            sb_start, sb_rows = (e_i * 2 * inner_e) // 128, inner_e // 128
            scale_attr = "gate_up_scale"
        elif proj_name == "up_proj":
            dst_w = exp.gate_up_proj[e_i * 2 * inner_e + inner_e : (e_i + 1) * 2 * inner_e]
            sb_start, sb_rows = (e_i * 2 * inner_e + inner_e) // 128, inner_e // 128
            scale_attr = "gate_up_scale"
        else:
            dst_w = exp.down_proj[e_i * hidden_e : (e_i + 1) * hidden_e]
            sb_start, sb_rows = (e_i * hidden_e) // 128, hidden_e // 128
            scale_attr = "down_scale"

        if fp8_host_experts:
            if is_s:
                exp.get_buffer(scale_attr)[sb_start : sb_start + sb_rows].copy_(tensor)
            else:
                dst_w.copy_(tensor)
            return
        if not has_fp8_mtp:
            _copy_tensor_to(dst_w, tensor)
            return
        pair_key = f"{e_i}.{proj_name}"
        other = pending_fp8.pop(pair_key, None)
        if other is None:
            pending_fp8[pair_key] = tensor
            return
        w2, s2 = (other, tensor) if is_s else (tensor, other)
        _copy_tensor_to(dst_w, _dequant_fp8_128(w2, s2))

    with torch.no_grad():
        for path, group in groupby(refs, key=lambda item: item[1].path):
            file = SafetensorsFile(path)
            try:
                for name, ref in group:
                    src = _read_tensor(file, ref)
                    dst = direct_targets.get(name)
                    if dst is not None:
                        if tuple(src.shape) != tuple(dst.shape):
                            raise ModelLoadError(
                                f"{root}: {name} shape {list(src.shape)} != {list(dst.shape)}",
                                context={"tensor": name},
                            )
                        _copy_tensor_to(dst, src)
                    else:
                        _load_expert_tensor(name, src)
            except BaseException:
                with contextlib.suppress(BufferError):
                    file.close()
                raise
            file.close()

    if paged_pool is not None and isinstance(mlp_mod, MoEBlock):
        pool_lid = paged_pool.num_layers - 1 if paged_pool_layer_id is None else paged_pool_layer_id
        mlp_mod.attach_paged_pool(paged_pool, layer_id=pool_lid)
    layer.eval()
    return layer
