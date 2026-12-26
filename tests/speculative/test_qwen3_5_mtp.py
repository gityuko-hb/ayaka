"""Native Qwen3.5 / Qwen3.6 / Qwen3.8 MTP drafter tests (unit + CUDA GPU)."""

from __future__ import annotations

import dataclasses
import json
import math
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model import ModelConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.configs.speculative import SpeculativeConfig
from ayaka.core.params import SamplingParams
from ayaka.core.types import ForwardMode
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

from ayaka.engine.build import plan_engine  # noqa: E402
from ayaka.engine.llm import LLM  # noqa: E402
from ayaka.engine.memory_setup import configure_weight_offload  # noqa: E402
from ayaka.kvcache.storage.pool import KVPool  # noqa: E402
from ayaka.kvcache.storage.spec import KVGroup  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.models.qwen3_5 import (  # noqa: E402
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from ayaka.models.qwen3_5_mtp import (  # noqa: E402
    describe_qwen3_5_mtp_bytes,
    is_qwen3_5_architecture,
    load_qwen3_5_mtp_layer,
)
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.speculative.mtp import MTPProposer  # noqa: E402
from ayaka.weights.quant import QuantFormat, read_quant_format  # noqa: E402
from fp8_support import fp8_data  # noqa: E402
from gpt2_support import tensor_data  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402
from tiny_model import patch_tokenizer_loading, tiny_tokenizer  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

_LINEAR = "linear_attention"
_FULL = "full_attention"


def _raw_qwen3_5_config(*, moe: bool, fp8: bool = False) -> dict[str, Any]:
    hidden = 128 if fp8 else 32
    head_dim = 64 if fp8 else 16
    num_heads = 4
    num_kv_heads = 2
    inter = 128 if fp8 else 64
    text_cfg: dict[str, Any] = {
        "vocab_size": 260,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 4,
        "layer_types": [_LINEAR, _LINEAR, _LINEAR, _FULL],
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "attn_output_gate": True,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16 if fp8 else 8,
        "linear_value_head_dim": 16 if fp8 else 8,
        "linear_conv_kernel_dim": 4,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 128,
        "mtp_num_hidden_layers": 1,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    if moe:
        text_cfg.update(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=128 if fp8 else 32,
            shared_expert_intermediate_size=128 if fp8 else 32,
        )
    raw: dict[str, Any] = {
        "architectures": [
            "Qwen3_5MoeForConditionalGeneration" if moe else "Qwen3_5ForConditionalGeneration"
        ],
        "tie_word_embeddings": False,
        "text_config": text_cfg,
    }
    if fp8:
        raw["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head"],
        }
    return raw


def _quantize_fp8_block(w: Any, block: int = 128) -> tuple[Any, Any]:
    rows, cols = w.shape
    rb, cb = rows // block, cols // block
    w_blocks = w.float().view(rb, block, cb, block)
    amax = w_blocks.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float32)
    expanded = scale.repeat_interleave(block, 0).repeat_interleave(block, 1)
    q = (w.float() / expanded).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


def _dequant_fp8_block(w: Any, scale: Any, block: int = 128) -> Any:
    rows, cols = w.shape
    expanded = scale.float().repeat_interleave(block, 0).repeat_interleave(block, 1)
    return w.float() * expanded[:rows, :cols]


def _encode_safetensors(tensors: dict[str, Any]) -> dict[str, Any]:
    return {
        name: fp8_data(val) if val.dtype == torch.float8_e4m3fn else tensor_data(val)
        for name, val in tensors.items()
    }


def _write_qwen3_5_mtp_checkpoint(
    directory: Path,
    *,
    moe: bool,
    stacked_experts: bool = False,
    fp8: bool = False,
    standalone_mtp: bool = False,
    seed: int = 19,
) -> tuple[ModelConfig, dict[str, Any]]:
    directory.mkdir(parents=True, exist_ok=True)
    raw = _raw_qwen3_5_config(moe=moe, fp8=fp8)
    cfg = ModelConfig.from_hf_config(raw)
    quant = read_quant_format(raw) if fp8 else None
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    cls = Qwen3_5MoeForConditionalGeneration if moe else Qwen3_5ForConditionalGeneration
    meta_model = cls(cfg, ops=ops, dtype=DType.FP32, quant=quant, device="meta")

    gen = torch.Generator().manual_seed(seed)
    base_state: dict[str, Any] = {}
    for spec in meta_model.checkpoint_specs():
        name = spec.name.replace("weight_scale", "weight_scale_inv")
        val = torch.randn(spec.shape, generator=gen)
        if spec.dtype is DType.FP8_E4M3:
            val = (val * 0.2).to(torch.float8_e4m3fn)
        elif name.endswith("scale_inv"):
            val = val.abs() * 0.02 + 0.005
        elif "a_log" in name:
            val = val * 0.3 - 0.8
        elif "norm" in name or "dt_bias" in name:
            val = val * 0.1
        else:
            val = val * 0.15
        base_state[name] = val

    # Build official Qwen3.5/3.6/3.8 mtp.* tensors.
    h = cfg.hidden_size
    qr = cfg.num_attention_heads * cfg.head_dim
    q_proj_r = 2 * qr if cfg.attn_output_gate else qr
    kvr = cfg.num_kv_heads * cfg.head_dim
    p = "mtp.layers.0."
    mtp_state: dict[str, Any] = {
        "mtp.pre_fc_norm_embedding.weight": torch.randn((h,), generator=gen) * 0.1,
        "mtp.pre_fc_norm_hidden.weight": torch.randn((h,), generator=gen) * 0.1,
        "mtp.fc.weight": torch.randn((h, 2 * h), generator=gen) * 0.12,
        "mtp.norm.weight": torch.randn((h,), generator=gen) * 0.1,
        f"{p}input_layernorm.weight": torch.randn((h,), generator=gen) * 0.1,
        f"{p}post_attention_layernorm.weight": torch.randn((h,), generator=gen) * 0.1,
        f"{p}self_attn.q_norm.weight": torch.randn((cfg.head_dim,), generator=gen) * 0.1,
        f"{p}self_attn.k_norm.weight": torch.randn((cfg.head_dim,), generator=gen) * 0.1,
    }

    def _add_proj(name: str, shape: tuple[int, int]) -> None:
        w = torch.randn(shape, generator=gen) * 0.12
        if fp8:
            qw, sc = _quantize_fp8_block(w)
            mtp_state[f"{name}.weight"] = qw
            mtp_state[f"{name}.weight_scale_inv"] = sc
        else:
            mtp_state[f"{name}.weight"] = w

    _add_proj(f"{p}self_attn.q_proj", (q_proj_r, h))
    _add_proj(f"{p}self_attn.k_proj", (kvr, h))
    _add_proj(f"{p}self_attn.v_proj", (kvr, h))
    _add_proj(f"{p}self_attn.o_proj", (h, qr))

    if moe:
        sh_i = cfg.shared_expert_intermediate_size
        mo_i = cfg.moe_intermediate_size
        mtp_state[f"{p}mlp.gate.weight"] = torch.randn((cfg.num_experts, h), generator=gen) * 0.12
        mtp_state[f"{p}mlp.shared_expert_gate.weight"] = torch.randn((1, h), generator=gen) * 0.12
        _add_proj(f"{p}mlp.shared_expert.gate_proj", (sh_i, h))
        _add_proj(f"{p}mlp.shared_expert.up_proj", (sh_i, h))
        _add_proj(f"{p}mlp.shared_expert.down_proj", (h, sh_i))
        if stacked_experts:
            gu_list, dn_list = [], []
            gu_s_list, dn_s_list = [], []
            for _ in range(cfg.num_experts):
                gw = torch.randn((2 * mo_i, h), generator=gen) * 0.12
                dw = torch.randn((h, mo_i), generator=gen) * 0.12
                if fp8:
                    qg, sg = _quantize_fp8_block(gw)
                    qd, sd = _quantize_fp8_block(dw)
                    gu_list.append(qg)
                    dn_list.append(qd)
                    gu_s_list.append(sg)
                    dn_s_list.append(sd)
                else:
                    gu_list.append(gw)
                    dn_list.append(dw)
            mtp_state[f"{p}mlp.experts.gate_up_proj"] = torch.stack(gu_list, dim=0)
            mtp_state[f"{p}mlp.experts.down_proj"] = torch.stack(dn_list, dim=0)
            if fp8:
                mtp_state[f"{p}mlp.experts.gate_up_proj_scale_inv"] = torch.stack(gu_s_list, dim=0)
                mtp_state[f"{p}mlp.experts.down_proj_scale_inv"] = torch.stack(dn_s_list, dim=0)
        else:
            for e_i in range(cfg.num_experts):
                _add_proj(f"{p}mlp.experts.{e_i}.gate_proj", (mo_i, h))
                _add_proj(f"{p}mlp.experts.{e_i}.up_proj", (mo_i, h))
                _add_proj(f"{p}mlp.experts.{e_i}.down_proj", (h, mo_i))
    else:
        _add_proj(f"{p}mlp.gate_proj", (cfg.intermediate_size, h))
        _add_proj(f"{p}mlp.up_proj", (cfg.intermediate_size, h))
        _add_proj(f"{p}mlp.down_proj", (h, cfg.intermediate_size))

    (directory / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    if standalone_mtp:
        write_safetensors(directory / "model.safetensors", _encode_safetensors(base_state))
        write_safetensors(directory / "mtp.safetensors", _encode_safetensors(mtp_state))
    else:
        write_safetensors(
            directory / "model.safetensors",
            _encode_safetensors(base_state | mtp_state),
        )
    return cfg, mtp_state


def _manual_qwen3_5_mtp_dense(
    mtp: dict[str, Any],
    input_embeds: Any,
    hidden_states: Any,
    config: ModelConfig,
) -> Any:
    """Reference Qwen3.5/3.6/3.8 MTP forward: unit-offset norms + [embed, hidden] concat."""

    def rms_unit(x: Any, w: Any) -> Any:
        var = x.float().pow(2).mean(-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + config.norm_eps) * (1.0 + w.float())).to(x.dtype)

    p = "mtp.layers.0."
    emb_n = rms_unit(input_embeds, mtp["mtp.pre_fc_norm_embedding.weight"])
    hid_n = rms_unit(hidden_states, mtp["mtp.pre_fc_norm_hidden.weight"])
    # Official Qwen3.5/3.6 order: embedding FIRST, hidden SECOND.
    x = torch.cat([emb_n, hid_n], dim=-1) @ mtp["mtp.fc.weight"].T
    res = x
    xn = rms_unit(x, mtp[f"{p}input_layernorm.weight"])

    seq = x.shape[0]
    heads, kv_heads, dim = config.num_attention_heads, config.num_kv_heads, config.head_dim
    rot_dim = int(dim * (config.partial_rotary_factor or 1.0))
    theta = float(config.rope_theta or 10000.0)
    pos = torch.arange(seq, device=x.device, dtype=torch.float32)
    inv = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / rot_dim)
    )
    ang = torch.outer(pos, inv)
    cos = torch.cat([ang, ang], dim=-1).cos().unsqueeze(1).to(x.dtype)
    sin = torch.cat([ang, ang], dim=-1).sin().unsqueeze(1).to(x.dtype)

    def rotate_partial(u: Any) -> Any:
        u_rot, u_pass = u[..., :rot_dim], u[..., rot_dim:]
        first, second = u_rot[..., : rot_dim // 2], u_rot[..., rot_dim // 2 :]
        rotated = u_rot * cos + torch.cat([-second, first], dim=-1) * sin
        return torch.cat([rotated, u_pass], dim=-1)

    q_full = (xn @ mtp[f"{p}self_attn.q_proj.weight"].T).view(seq, heads, 2 * dim)
    q, gate = q_full[..., :dim], q_full[..., dim:]
    k = (xn @ mtp[f"{p}self_attn.k_proj.weight"].T).view(seq, kv_heads, dim)
    v = (xn @ mtp[f"{p}self_attn.v_proj.weight"].T).view(seq, kv_heads, dim)
    q = rotate_partial(rms_unit(q, mtp[f"{p}self_attn.q_norm.weight"]))
    k = rotate_partial(rms_unit(k, mtp[f"{p}self_attn.k_norm.weight"]))
    k_rep = k.repeat_interleave(heads // kv_heads, dim=1)
    v_rep = v.repeat_interleave(heads // kv_heads, dim=1)
    scores = torch.einsum("thd,shd->hts", q.float(), k_rep.float()) / math.sqrt(dim)
    mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=x.device), diagonal=1)
    attn = torch.einsum(
        "hts,shd->thd", scores.masked_fill(mask, float("-inf")).softmax(-1), v_rep.float()
    ).to(x.dtype)
    attn = attn * torch.sigmoid(gate)
    x = res + attn.reshape(seq, -1) @ mtp[f"{p}self_attn.o_proj.weight"].T
    res = x
    xn = rms_unit(x, mtp[f"{p}post_attention_layernorm.weight"])
    gated = torch.nn.functional.silu(xn @ mtp[f"{p}mlp.gate_proj.weight"].T) * (
        xn @ mtp[f"{p}mlp.up_proj.weight"].T
    )
    x = gated @ mtp[f"{p}mlp.down_proj.weight"].T
    return rms_unit(x + res, mtp["mtp.norm.weight"])


@pytest.mark.unit
def test_qwen3_5_mtp_config_parsing_and_vram_sizing() -> None:
    raw_q36_fp8: dict[str, Any] = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 512,
            "num_hidden_layers": 40,
            "layer_types": [_LINEAR, _LINEAR, _LINEAR, _FULL] * 10,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "attn_output_gate": True,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "mtp_num_hidden_layers": 1,
            "max_position_embeddings": 262144,
        },
    }
    cfg = ModelConfig.from_hf_config(raw_q36_fp8)
    assert cfg.num_nextn_predict_layers == 1
    assert is_qwen3_5_architecture(cfg.architecture)

    fp8_quant = QuantFormat(
        producer="fp8",
        weight_dtype=DType.FP8_E4M3,
        scale_layout="block",
        block=(128, 128),
        scale_name="weight_scale_inv",
    )
    resident_bytes = describe_qwen3_5_mtp_bytes(
        cfg, dtype=DType.BF16, quant=fp8_quant, offload_experts=False
    )
    paged_bytes = describe_qwen3_5_mtp_bytes(
        cfg, dtype=DType.BF16, quant=fp8_quant, offload_experts=True
    )
    # Resident includes 256 FP8 routed experts (~768 MiB); paged offload keeps VRAM < 50 MiB!
    assert resident_bytes > 750 * 1024 * 1024
    assert paged_bytes < 50 * 1024 * 1024


@pytest.mark.unit
@pytest.mark.parametrize("standalone_mtp", [False, True])
def test_qwen3_5_mtp_dense_forward_matches_reference(tmp_path: Path, standalone_mtp: bool) -> None:
    d = tmp_path / f"q35-dense-{standalone_mtp}"
    cfg, mtp_state = _write_qwen3_5_mtp_checkpoint(d, moe=False, standalone_mtp=standalone_mtp)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model: Any = load_model(ModelSourceConfig(str(d)), DeviceConfig(dtype=DType.FP32), ops=ops)
    mtp_layer = load_qwen3_5_mtp_layer(
        d,
        cfg,
        rotary=model.rotary,
        ops=ops,
        dtype=DType.FP32,
        device="cpu",
        layer_id=cfg.num_layers,
    )
    param_bytes = sum(p.numel() * p.element_size() for p in mtp_layer.parameters())
    assert param_bytes == describe_qwen3_5_mtp_bytes(cfg, dtype=DType.FP32)

    [group] = model.kv_specs(block_size=4, layout=ops.kvcache.layout())
    full_group = KVGroup(
        layer_ids=(*group.layer_ids, cfg.num_layers),
        spec=dataclasses.replace(group.spec, num_layers=group.spec.num_layers + 1),
    )
    pool = KVPool(full_group, 8, device="cpu")
    bufs = {lid: pool.buffers(lid) for lid in full_group.layer_ids}
    seq = 6
    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    meta = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([seq], dtype=torch.int32),
        torch.tensor([seq], dtype=torch.int32),
        bt,
        4,
    )
    emb = torch.randn((seq, cfg.hidden_size), generator=torch.Generator().manual_seed(3))
    hid = torch.randn((seq, cfg.hidden_size), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        actual = mtp_layer(emb, hid, ForwardContext(meta, bufs))
        expected = _manual_qwen3_5_mtp_dense(mtp_state, emb, hid, cfg)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("stacked", "fp8"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_qwen3_5_mtp_moe_loader_and_paged_offload_parity(
    tmp_path: Path, stacked: bool, fp8: bool
) -> None:
    d = tmp_path / f"q35-moe-s{int(stacked)}-f{int(fp8)}"
    cfg, _ = _write_qwen3_5_mtp_checkpoint(d, moe=True, stacked_experts=stacked, fp8=fp8)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    src = ModelSourceConfig(str(d), offline=True)
    model_res: Any = load_model(src, DeviceConfig(dtype=DType.FP32), ops=ops)
    model_paged: Any = load_model(
        src, DeviceConfig(dtype=DType.FP32), ops=ops, offload_experts_to_cpu=True
    )
    offload = configure_weight_offload(
        model_paged,
        EngineConfig(source=src, host_memory=HostMemoryConfig(paged_expert_slots=8)),
        ops=ops,
        device="cpu",
        extra_layers=1,
    )
    assert offload.paged_expert_pool is not None
    assert offload.paged_expert_pool.num_layers == cfg.num_layers + 1

    mtp_res = load_qwen3_5_mtp_layer(
        d,
        cfg,
        rotary=model_res.rotary,
        ops=ops,
        dtype=DType.FP32,
        device="cpu",
        layer_id=cfg.num_layers,
        quant=model_res.quant_format,
    )
    mtp_paged = load_qwen3_5_mtp_layer(
        d,
        cfg,
        rotary=model_paged.rotary,
        ops=ops,
        dtype=DType.FP32,
        device="cpu",
        layer_id=cfg.num_layers,
        quant=model_paged.quant_format,
        offload_experts_to_cpu=True,
        paged_pool=offload.paged_expert_pool,
        paged_pool_layer_id=offload.paged_moe_layers,
    )
    [group] = model_res.kv_specs(block_size=4, layout=ops.kvcache.layout())
    full_group = KVGroup(
        layer_ids=(*group.layer_ids, cfg.num_layers),
        spec=dataclasses.replace(group.spec, num_layers=group.spec.num_layers + 1),
    )
    pool_r = KVPool(full_group, 8, device="cpu")
    pool_p = KVPool(full_group, 8, device="cpu")
    bufs_r = {lid: pool_r.buffers(lid) for lid in full_group.layer_ids}
    bufs_p = {lid: pool_p.buffers(lid) for lid in full_group.layer_ids}
    seq = 5
    bt = torch.tensor([[1, 2]], dtype=torch.int32)
    meta = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([seq], dtype=torch.int32),
        torch.tensor([seq], dtype=torch.int32),
        bt,
        4,
    )
    emb = torch.randn((seq, cfg.hidden_size), generator=torch.Generator().manual_seed(7))
    hid = torch.randn((seq, cfg.hidden_size), generator=torch.Generator().manual_seed(8))
    with torch.no_grad():
        out_res = mtp_res(emb, hid, ForwardContext(meta, bufs_r))
        out_paged = mtp_paged(emb, hid, ForwardContext(meta, bufs_p))
    torch.testing.assert_close(out_paged, out_res, atol=1e-4, rtol=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("moe", [False, True])
@pytest.mark.parametrize("mtp_depth", [1, 2, 3])
def test_qwen3_5_e2e_mtp_greedy_parity_with_gdn_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moe: bool, mtp_depth: int
) -> None:
    """End-to-end hybrid GDN + Full-Attn Qwen3.5 greedy parity across MTP depths 1..3."""
    patch_tokenizer_loading(monkeypatch)
    d = tmp_path / f"q35-e2e-m{int(moe)}-d{mtp_depth}"
    _write_qwen3_5_mtp_checkpoint(d, moe=moe, seed=31 + mtp_depth)

    host_mem = HostMemoryConfig(paged_expert_slots=8) if moe else HostMemoryConfig()
    plain_cfg = EngineConfig(
        source=ModelSourceConfig(str(d), offline=True),
        cache=CacheConfig(block_size=4, num_blocks=65),
        host_memory=host_mem,
    )
    mtp_cfg = EngineConfig(
        source=ModelSourceConfig(str(d), offline=True),
        cache=CacheConfig(block_size=4, num_blocks=65),
        host_memory=host_mem,
        speculative=SpeculativeConfig(
            enabled=True,
            method="mtp",
            controller="fixed",
            fixed_k=mtp_depth,
            max_draft_tokens=mtp_depth,
            mtp_depth=mtp_depth,
        ),
    )
    plan = plan_engine(mtp_cfg)
    assert plan.budget.loaded_drafts == ("mtp",)
    # Base model has 1 full-attention layer (layer 3) + 1 MTP layer (layer 4) = 2 KV layers.
    assert plan.group.spec.num_layers == 2

    prompts = [(1, 3, 5, 7, 9, 11), (1, 3, 5, 7, 13, 15)]
    with LLM.from_config(plain_cfg, tokenizer=tiny_tokenizer()) as plain_llm:
        plain_outs = plain_llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=12))
        assert isinstance(plain_outs, list)
        expected = [o.outputs[0].token_ids for o in plain_outs]

    with LLM.from_config(mtp_cfg, tokenizer=tiny_tokenizer()) as mtp_llm:
        mtp_outs = mtp_llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=12))
        assert isinstance(mtp_outs, list)
        assert [o.outputs[0].token_ids for o in mtp_outs] == expected
        # Follow-up prompt reusing shared block 0 (with lookahead=1) + GDN state checkpoint!
        warm = mtp_llm.generate((1, 3, 5, 7, 9, 21), SamplingParams(temperature=0.0, max_tokens=8))
        assert not isinstance(warm, list)
        assert len(warm.outputs[0].token_ids) == 8
        assert mtp_llm.engine.runner.proposer is not None


@pytest.mark.gpu
def test_qwen3_5_moe_fp8_paged_mtp_cuda_greedy_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real CUDA end-to-end parity for FP8 Qwen3.5 MoE + PagedExpertPool + native MTP depth=2."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    patch_tokenizer_loading(monkeypatch)
    d = tmp_path / "q35-moe-fp8-cuda"
    _write_qwen3_5_mtp_checkpoint(d, moe=True, fp8=True, seed=41)

    dev_cfg = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",), graph_buckets=(1,))
    host_mem = HostMemoryConfig(paged_expert_slots=8)
    plain_cfg = EngineConfig(
        source=ModelSourceConfig(str(d), offline=True),
        device=dev_cfg,
        cache=CacheConfig(block_size=4, num_blocks=65),
        host_memory=host_mem,
    )
    mtp_cfg = EngineConfig(
        source=ModelSourceConfig(str(d), offline=True),
        device=dev_cfg,
        cache=CacheConfig(block_size=4, num_blocks=65),
        host_memory=host_mem,
        speculative=SpeculativeConfig(
            enabled=True,
            method="mtp",
            controller="fixed",
            fixed_k=2,
            max_draft_tokens=2,
            mtp_depth=2,
        ),
    )
    prompt = (1, 3, 5, 7, 9, 11, 13)
    with LLM.from_config(plain_cfg, tokenizer=tiny_tokenizer()) as plain_llm:
        plain_res = plain_llm.generate(prompt, SamplingParams(temperature=0.0, max_tokens=10))
        assert not isinstance(plain_res, list)
        expected = plain_res.outputs[0].token_ids

    with LLM.from_config(mtp_cfg, tokenizer=tiny_tokenizer()) as mtp_llm:
        mtp_res = mtp_llm.generate(prompt, SamplingParams(temperature=0.0, max_tokens=10))
        assert not isinstance(mtp_res, list)
        assert mtp_res.outputs[0].token_ids == expected
        # Verify the MTP proposer stayed live (never disabled itself on step update)!
        assert mtp_llm.engine.runner.proposer is not None


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize(
    ("moe", "depth", "host_threads"),
    [(False, 2, 0), (True, 1, 0), (True, 3, 0), (True, 3, 2)],
)
def test_captured_draft_chains_draft_what_the_eager_drafter_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moe: bool, depth: int, host_threads: int
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    patch_tokenizer_loading(monkeypatch)
    _write_qwen3_5_mtp_checkpoint(tmp_path, moe=moe, fp8=moe, seed=43)
    config = EngineConfig(
        source=ModelSourceConfig(str(tmp_path), offline=True),
        device=DeviceConfig(
            device="cuda", dtype=DType.BF16, backends=("torch",), graph_buckets=(1, 2)
        ),
        cache=CacheConfig(block_size=4, num_blocks=65, prefix_cache=False),
        scheduler=SchedulerConfig(max_running=2, max_tokens_per_step=32),
        host_memory=HostMemoryConfig(
            paged_expert_slots=16 if moe else 0, paged_expert_host_threads=host_threads
        ),
        speculative=SpeculativeConfig(
            enabled=True,
            method="mtp",
            controller="fixed",
            fixed_k=depth,
            max_draft_tokens=depth,
            mtp_depth=depth,
        ),
    )
    prompts = [(1, 3, 5, 7, 9, 11, 13), (2, 4, 6, 8)]
    params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)

    def drafts(*, captured: bool) -> tuple[list[Any], list[Any], int]:
        seen: list[Any] = []
        with monkeypatch.context() as patch:
            if not captured:
                patch.setattr(MTPProposer, "capture_graphs", lambda self, **_: 0)
            with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
                proposer: Any = llm.engine.runner.proposer
                observe = proposer.observe_decode_like

                def watch(*args: Any) -> None:
                    observe(*args)
                    proposer._settle()
                    seen.append([proposer._states[r].draft_tokens for r in args[0]])

                proposer.observe_decode_like = watch
                outputs = llm.generate(prompts, params)
                assert isinstance(outputs, list)
                assert llm.engine.runner.proposer is proposer  # it did not disable itself
                return [o.outputs[0].token_ids for o in outputs], seen, proposer.graph_replays

    tokens, eager, none = drafts(captured=False)
    assert none == 0
    same, chained, replays = drafts(captured=True)
    assert replays == len(chained) > 0
    assert same == tokens
    assert chained == eager
    assert max(len(chain) for step in chained for chain in step) == depth


@pytest.mark.gpu
def test_a_host_resident_embedding_serves_ids_made_in_a_graph() -> None:
    from ayaka.layers.embedding.token import TokenEmbedding
    from ayaka.ops.backends.cuda import kernels

    if not torch.cuda.is_available() or not kernels.is_available():
        pytest.skip("CUDA device and native kernels required")
    ops = load_backend(["torch"], device="cuda", dtype=DType.BF16)
    table = TokenEmbedding(
        500, 64, ops=ops, dtype=torch.bfloat16, device="cuda", host_resident=True
    )
    with torch.no_grad():
        table.weight.copy_(torch.randn(500, 64))
    assert table.weight.device.type == "cpu"
    assert table.enable_graph_lookup()
    ids = torch.zeros(5, dtype=torch.int64, device="cuda")
    found = torch.zeros((5, 64), dtype=torch.bfloat16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        found.copy_(table((ids + 1) % 500))
    for start in (0, 7, 494):
        wanted = torch.arange(start, start + 5) % 500
        ids.copy_((wanted - 1) % 500)
        graph.replay()
        assert torch.equal(found.cpu(), table.weight[wanted])
