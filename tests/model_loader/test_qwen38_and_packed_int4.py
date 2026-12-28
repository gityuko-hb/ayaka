"""Tests for Qwen3.8-27B Dense Hybrid (BF16 + AYPK_LAYOUT_PACKED_INT4=6) pack & load."""

from __future__ import annotations

import gc
import json
from typing import TYPE_CHECKING, Any, cast

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.layers.linear import Linear  # noqa: E402
from ayaka.layers.quantization.w4a16 import W4A16Method  # noqa: E402
from ayaka.model_loader.aypk_builder import start_aypk_build  # noqa: E402
from ayaka.model_loader.loader import describe_model, load_model  # noqa: E402
from ayaka.model_loader.packer import load_model_from_aypk, pack_checkpoint  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.aypk import AYPK_LAYOUT_PACKED_INT4, AypkFile  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def _qwen38_dense_hybrid_config(*, quant: dict[str, Any] | None = None) -> dict[str, Any]:
    """Miniature Qwen3.8-27B Dense Hybrid config (GDN linear attention + full attention)."""
    cfg: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 256,
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 8,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
        },
    }
    if quant is not None:
        cfg["quantization_config"] = quant
    return cfg


def _write_qwen38_checkpoint(
    directory: Path, *, packed_int4: bool, dtype: Any = torch.bfloat16
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    quant = (
        {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "version": "gemm",
        }
        if packed_int4
        else None
    )
    cfg = _qwen38_dense_hybrid_config(quant=quant)
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    # Build meta model to get exact expected checkpoint specs (incl. QuantPlan exceptions).
    _, meta = describe_model(
        ModelSourceConfig(str(directory), offline=True),
        DeviceConfig(device="cpu", dtype=DType.BF16 if dtype == torch.bfloat16 else DType.FP16),
    )
    mapping = type(meta).weight_mapping(meta.config)
    torch.manual_seed(17)
    entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    tok_map = {
        DType.BF16: ("BF16", torch.bfloat16),
        DType.FP16: ("F16", torch.float16),
        DType.FP32: ("F32", torch.float32),
        DType.INT32: ("I32", torch.int32),
    }

    # Map internal spec name back to official HF Qwen3.5 / Qwen3.8 checkpoint name.
    def hf_name(spec_name: str) -> str:
        if spec_name.startswith("lm_head."):
            return spec_name
        out = spec_name
        if ".attn.conv1d_weight" in out:
            out = out.replace(".attn.conv1d_weight", ".linear_attn.conv1d.weight")
        elif ".attn.a_log" in out:
            out = out.replace(".attn.a_log", ".linear_attn.A_log")
        elif ".attn.dt_bias" in out:
            out = out.replace(".attn.dt_bias", ".linear_attn.dt_bias")
        elif ".attn.norm_weight" in out:
            out = out.replace(".attn.norm_weight", ".linear_attn.norm.weight")
        elif any(
            k in out
            for k in (
                ".attn.in_proj_qkv",
                ".attn.in_proj_z",
                ".attn.in_proj_a",
                ".attn.in_proj_b",
                ".attn.out_proj",
            )
        ):
            out = out.replace(".attn.", ".linear_attn.")
        elif ".attn." in out:
            out = out.replace(".attn.", ".self_attn.")
        return f"model.language_model.{out}"

    # Verify our mapping reverses cleanly against weight_mapping + quant suffixes.
    from ayaka.model_loader.loader import _mapping  # pyright: ignore[reportPrivateUsage]

    full_mapping = _mapping(meta)
    for spec in meta.checkpoint_specs():
        tok, tdt = tok_map[spec.dtype]
        if tdt == torch.int32:
            t = torch.randint(-1000, 1000, spec.shape, dtype=torch.int32)
        else:
            t = (torch.randn(spec.shape, dtype=torch.float32) * 0.05).to(tdt)
        raw_name = hf_name(spec.name)
        if packed_int4:
            if raw_name.endswith(".weight") and spec.dtype is DType.INT32:
                raw_name = raw_name.removesuffix(".weight") + ".qweight"
            elif raw_name.endswith(".weight_scale"):
                raw_name = raw_name.removesuffix(".weight_scale") + ".scales"
            elif raw_name.endswith(".weight_zero_point"):
                raw_name = raw_name.removesuffix(".weight_zero_point") + ".qzeros"
        assert full_mapping.target(raw_name) == spec.name, (
            f"unmapped {raw_name} -> {full_mapping.target(raw_name)} != {spec.name}"
        )
        entries[raw_name] = (
            tok,
            tuple(spec.shape),
            t.contiguous().view(torch.uint8).numpy().tobytes(),
        )

    # Also test multi-shard streaming (2 shards).
    keys = list(entries)
    mid = len(keys) // 2
    write_safetensors(
        directory / "model-00001-of-00002.safetensors", {k: entries[k] for k in keys[:mid]}
    )
    write_safetensors(
        directory / "model-00002-of-00002.safetensors", {k: entries[k] for k in keys[mid:]}
    )
    del mapping
    return directory


def _run_logits(model: Any, tokens: Any) -> Any:
    from ayaka.core.types import ForwardMode
    from ayaka.kvcache.storage.pool import KVPool, RecurrentStatePool
    from ayaka.kvcache.storage.spec import KVGroup
    from ayaka.ops.linear_attention import LinearAttentionMetadata

    block_size = 16
    specs = model.kv_specs(block_size=block_size, layout=model.ops.kvcache.layout())
    kv_groups = [g for g in specs if isinstance(g, KVGroup)]
    kv_pools = [KVPool(g, 4, device="cpu") for g in kv_groups]
    kv_bufs = {lid: pool.buffers(lid) for pool in kv_pools for lid in pool.group.layer_ids}
    st_group = model.state_spec()
    assert st_group is not None
    st_pool = RecurrentStatePool(st_group, max_slots=2, device="cpu")
    st_bufs = {lid: st_pool.buffers(lid) for lid in st_group.layer_ids}
    seq_len = int(tokens.shape[0])
    meta = model.ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([seq_len], dtype=torch.int32),
        torch.tensor([seq_len], dtype=torch.int32),
        torch.tensor([[1]], dtype=torch.int32),
        block_size,
    )
    lin_meta = LinearAttentionMetadata(
        is_prefill=True,
        cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32),
        state_slots=torch.tensor([0], dtype=torch.int32),
        rows_per_request=torch.tensor([seq_len], dtype=torch.int32),
    )
    with torch.no_grad():
        hidden = model(
            tokens,
            ForwardContext(
                attention=meta,
                kv_buffers=kv_bufs,
                state_buffers=st_bufs,
                linear_attention=lin_meta,
            ),
        )
        return model.compute_logits(hidden)


def test_qwen38_dense_hybrid_bf16_stream_pack_and_teepack_bit_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qwen3.8 Dense Hybrid BF16 packs bit-exact via standalone AypkBuildHandle and Tee-Pack."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache_standalone"))
    ckpt = _write_qwen38_checkpoint(tmp_path / "q38_bf16", packed_int4=False, dtype=torch.bfloat16)
    dev = DeviceConfig(device="cpu", dtype=DType.BF16, backends=("torch",))

    ref = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="off"), dev)
    report = start_aypk_build(ckpt, compute_dtype=DType.BF16, fsync=False).wait()
    assert report.output_path.is_file()

    packed = load_model(
        ModelSourceConfig(str(ckpt), offline=True, pack_cache="require", pack_verify="full"),
        dev,
        weight_residency="resident",
    )
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), packed.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1, p2), n1

    ids = torch.tensor([1, 5, 9, 13], dtype=torch.long)
    assert torch.equal(_run_logits(ref, ids), _run_logits(packed, ids))

    # Also verify Tee-Pack path on a clean cache dir matches standalone CRC32s!
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache_teepack"))
    teed = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="auto"), dev)
    handle = getattr(teed, "_aypk_build_handle", None)
    assert handle is not None
    tee_report = handle.wait(timeout=10.0)
    with AypkFile(report.output_path) as f_a, AypkFile(tee_report.output_path) as f_b:
        assert set(f_a.tensors) == set(f_b.tensors)
        for name in f_a.tensors:
            assert f_a.tensors[name].crc32 == f_b.tensors[name].crc32, name


def test_qwen38_dense_hybrid_packed_int4_layout_6_roundtrip_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qwen3.8 Dense Hybrid W4A16 emits AYPK_LAYOUT_PACKED_INT4=6 and validates spec on load."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    ckpt = _write_qwen38_checkpoint(tmp_path / "q38_int4", packed_int4=True, dtype=torch.float16)
    dev = DeviceConfig(device="cpu", dtype=DType.FP16, backends=("torch",))

    ref = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="off"), dev)
    w4_linears = [
        m for m in ref.modules() if isinstance(m, Linear) and isinstance(m.method, W4A16Method)
    ]
    assert len(w4_linears) > 0

    report = pack_checkpoint(ckpt, compute_dtype=DType.FP16, fsync=False)
    with AypkFile(report.output_path) as packed_file:
        int4_entries = [
            e for e in packed_file.tensors.values() if e.layout == AYPK_LAYOUT_PACKED_INT4
        ]
        assert len(int4_entries) == 2 * len(w4_linears)  # weight + weight_zero_point
        spec = packed_file.metadata.get("packed_int4_spec")
        assert isinstance(spec, dict)
        assert spec["packing"] == "awq"
        assert spec["group_size"] == 128
        assert spec["quant_modules"] == len(w4_linears)

    loaded = load_model(
        ModelSourceConfig(str(ckpt), offline=True, pack_cache="require", pack_verify="full"),
        dev,
        weight_residency="resident",
    )
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), loaded.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1, p2), n1

    ids = torch.tensor([2, 6, 10, 14], dtype=torch.long)
    assert torch.equal(_run_logits(ref, ids), _run_logits(loaded, ids))

    # Zero-copy mmap reload also matches bit-exact!
    mapped = load_model(
        ModelSourceConfig(str(ckpt), offline=True, pack_cache="require", pack_verify="full"),
        dev,
        weight_residency="mmap",
    )
    assert torch.equal(_run_logits(ref, ids), _run_logits(mapped, ids))
    lease = cast("Any", mapped)._aypk_mmap_lease
    assert lease is not None
    del mapped
    gc.collect()
    lease.close()

    # Negative check: loading a packed INT4 AYPK01 into an unquantized model fails cleanly.
    bf16_ckpt = _write_qwen38_checkpoint(
        tmp_path / "q38_unq", packed_int4=False, dtype=torch.float16
    )
    _, unq_model = describe_model(ModelSourceConfig(str(bf16_ckpt), offline=True), dev)
    unq_model.to_empty(device="cpu")
    with pytest.raises(ModelLoadError, match="AYPK_LAYOUT_PACKED_INT4"):
        load_model_from_aypk(unq_model, report.output_path)
