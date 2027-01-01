"""Tests for AYPK01 local packed cache, zero-copy mmap loading, and `ayaka pack` CLI."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from typing import TYPE_CHECKING, Any, cast

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.core.types import ForwardMode  # noqa: E402
from ayaka.entrypoints.cli._flags import build_parser  # noqa: E402
from ayaka.entrypoints.cli.command import main as cli_main  # noqa: E402
from ayaka.kvcache.storage.pool import KVPool  # noqa: E402
from ayaka.kvcache.storage.spec import KVGroup  # noqa: E402
from ayaka.layers.context import ForwardContext  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.model_loader.packer import aypk_cache_path, pack_checkpoint  # noqa: E402
from ayaka.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.aypk import (  # noqa: E402
    AYPK_ALIGNMENT,
    AYPK_LAYOUT_RHT_LUT3,
    AYPK_LAYOUT_ROW_MAJOR,
    AypkFile,
    write_aypk,
)
from safetensors_files import ITEMSIZE, write_safetensors  # noqa: E402
from tiny_model import write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.models.base import CausalLM
    from ayaka.utils.mmap_utils import MmapLease


_TOKENS: dict[Any, str] = {torch.float32: "F32", torch.float16: "F16", torch.bfloat16: "BF16"}


def _save_shard(path: Path, tensors: dict[str, Any]) -> None:
    """Write one shard with the repository's own writer, which needs no ``safetensors`` package."""
    entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for name, tensor in tensors.items():
        payload = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        entries[name] = (_TOKENS[tensor.dtype], tuple(tensor.shape), payload)
        assert len(payload) == tensor.numel() * ITEMSIZE[_TOKENS[tensor.dtype]]
    write_safetensors(path, entries)


def _write_tiny_qwen35_moe_checkpoint(
    directory: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 4,
    hidden_size: int = 128,
    moe_intermediate_size: int = 128,
    dtype: Any = torch.float32,
    num_shards: int = 2,
    seed: int = 7,
) -> Path:
    """Write a synthetic split-2D Qwen3.5 MoE safetensors checkpoint for packing tests."""
    directory.mkdir(parents=True, exist_ok=True)
    cfg_dict: dict[str, Any] = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "vocab_size": 128,
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "hidden_act": "silu",
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "layer_types": ["full_attention"] * num_layers,
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": moe_intermediate_size,
            "shared_expert_intermediate_size": moe_intermediate_size,
            "norm_topk_prob": True,
            "tie_word_embeddings": False,
        },
    }
    (directory / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    # Build a meta model to obtain every expected split-2D checkpoint tensor name & shape.
    from ayaka.configs.model import ModelConfig

    mcfg = ModelConfig.from_hf_config(cfg_dict)
    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32, head_dim=mcfg.head_dim)
    meta = Qwen3_5MoeForConditionalGeneration(mcfg, ops=ops, dtype=DType.FP32, device="meta")
    gen = torch.Generator().manual_seed(seed)

    tensors: dict[str, Any] = {}
    for spec in meta.checkpoint_specs():
        # Prefix with model.language_model. as in HuggingFace Qwen3.5/Qwen3.6 checkpoints.
        hf_name = (
            spec.name
            if spec.name.startswith("lm_head.")
            else f"model.language_model.{spec.name.replace('.attn.', '.self_attn.')}"
        )
        t = (torch.randn(spec.shape, generator=gen, dtype=torch.float32) * 0.05).to(dtype)
        tensors[hf_name] = t

    keys = sorted(tensors)
    shards: list[dict[str, Any]] = [{} for _ in range(num_shards)]
    weight_map: dict[str, str] = {}
    for idx, key in enumerate(keys):
        shard_idx = idx % num_shards
        fname = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        shards[shard_idx][key] = tensors[key]
        weight_map[key] = fname
    for shard_idx, shard in enumerate(shards):
        fname = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        _save_shard(directory / fname, shard)
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return directory


def _param_sha256_map(model: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, p in model.named_parameters():
        raw = p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        result[name] = hashlib.sha256(raw).hexdigest()
    for prefix, mod in model.named_modules():
        if isinstance(mod, MoEBlock) and mod.experts.host_slab is not None:
            gu, dn = mod.experts.stacked()
            gu_raw = (
                gu.reshape(-1, mod.experts.hidden_size)
                .detach()
                .cpu()
                .contiguous()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            dn_raw = (
                dn.reshape(-1, mod.experts.intermediate_size)
                .detach()
                .cpu()
                .contiguous()
                .view(torch.uint8)
                .numpy()
                .tobytes()
            )
            result[f"{prefix}.experts.gate_up_proj"] = hashlib.sha256(gu_raw).hexdigest()
            result[f"{prefix}.experts.down_proj"] = hashlib.sha256(dn_raw).hexdigest()
    return result


def _forward_logits(model: CausalLM, ids: Any) -> Any:
    device = str(ids.device)
    seq_len = int(ids.shape[0])
    block_size = 16
    groups = [
        g
        for g in model.kv_specs(block_size=block_size, layout=model.ops.kvcache.layout())
        if isinstance(g, KVGroup)
    ]
    pools = [KVPool(group, 4, device=device) for group in groups]
    kv_bufs = {lid: pool.buffers(lid) for pool in pools for lid in pool.group.layer_ids}
    meta = model.ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([seq_len], dtype=torch.int32, device=ids.device),
        torch.tensor([seq_len], dtype=torch.int32, device=ids.device),
        torch.tensor([[1]], dtype=torch.int32, device=ids.device),
        block_size,
    )
    with torch.no_grad():
        hidden = model(ids, ForwardContext(attention=meta, kv_buffers=kv_bufs))
        return model.compute_logits(hidden)


@pytest.mark.unit
def test_aypk_wire_format_alignment_and_crc32(tmp_path: Path) -> None:
    """Payloads must be 4 KiB-aligned, non-overlapping, and detect 1-byte corruption via CRC32."""
    out = tmp_path / "sample.ayaka"
    sha = hashlib.sha256(b"source-v1").digest()
    a = torch.arange(3, dtype=torch.float32)  # 12 bytes (odd size)
    b = torch.arange(1025, dtype=torch.float32)  # 4100 bytes (> 1 page)

    entries = [
        ("a", DType.FP32, (3,), AYPK_LAYOUT_ROW_MAJOR, a.view(torch.uint8).numpy().tobytes()),
        ("b", DType.FP32, (1025,), AYPK_LAYOUT_ROW_MAJOR, b.view(torch.uint8).numpy().tobytes()),
        ("c", DType.FP16, (0, 4), AYPK_LAYOUT_ROW_MAJOR, b""),
    ]
    total = write_aypk(out, entries, source_sha256=sha, metadata={"arch": "test"}, fsync=False)
    assert total == out.stat().st_size

    with AypkFile(out, expected_source_sha256=sha) as reader:
        assert reader.alignment == AYPK_ALIGNMENT
        assert reader.metadata["arch"] == "test"
        for name, entry in reader.tensors.items():
            assert entry.offset % AYPK_ALIGNMENT == 0
            assert reader.verify_crc32(name)
        mv_a = reader.read("a")
        mv_b = reader.read("b")
        try:
            assert bytes(mv_a) == a.view(torch.uint8).numpy().tobytes()
            assert bytes(mv_b) == b.view(torch.uint8).numpy().tobytes()
        finally:
            mv_a.release()
            mv_b.release()
        offset_b = reader.tensors["b"].offset

    # Corrupt 1 byte inside tensor b and verify CRC32 detects it.
    buf = bytearray(out.read_bytes())
    buf[offset_b + 7] ^= 0xFF
    out.write_bytes(bytes(buf))
    with AypkFile(out, expected_source_sha256=sha) as reader:
        assert reader.verify_crc32("a") is True
        assert reader.verify_crc32("b") is False


@pytest.mark.unit
def test_aypk_defensive_rejection_and_atomic_cleanup(tmp_path: Path) -> None:
    """Corrupt magic, version, truncation, and source SHA-256 mismatch raise ModelLoadError."""
    out = tmp_path / "bad.ayaka"
    sha = b"\x11" * 32
    write_aypk(
        out,
        [("w", DType.FP32, (4,), AYPK_LAYOUT_ROW_MAJOR, b"\x00" * 16)],
        source_sha256=sha,
        fsync=False,
    )

    with pytest.raises(ModelLoadError, match="source_sha256 mismatch"):
        AypkFile(out, expected_source_sha256=b"\x22" * 32)

    raw = bytearray(out.read_bytes())
    bad_magic = tmp_path / "magic.ayaka"
    bad_magic.write_bytes(b"NOPE0000" + bytes(raw[8:]))
    with pytest.raises(ModelLoadError, match="invalid AYPK magic"):
        AypkFile(bad_magic)

    truncated = tmp_path / "trunc.ayaka"
    truncated.write_bytes(bytes(raw[:40]))
    with pytest.raises(ModelLoadError, match="too small"):
        AypkFile(truncated)

    # Invalid byte length should fail without leaving stray .part files behind.
    fail_out = tmp_path / "atomic_fail.ayaka"
    with pytest.raises(ValueError, match="disagrees"):
        write_aypk(
            fail_out,
            [("w", DType.FP32, (4,), AYPK_LAYOUT_ROW_MAJOR, b"\x00" * 8)],
            source_sha256=sha,
            fsync=False,
        )
    assert not fail_out.exists()
    assert list(tmp_path.glob("*.part")) == []


@pytest.mark.unit
def test_aypk_bit_exact_roundtrip_tied_gpt2_and_zero_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Packing and zero-copy mmap loading GPT-2 preserves tied weights and bit-exact outputs."""
    cache_root = tmp_path / "ayaka_cache"
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(cache_root))

    ckpt = write_tiny_gpt2(tmp_path / "tiny_gpt2").directory
    report = pack_checkpoint(ckpt, compute_dtype=DType.FP32, fsync=False)
    assert report.output_path.is_file()

    dev = DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",))
    ref = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="off"), dev)
    packed = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="require"), dev)

    assert _param_sha256_map(ref) == _param_sha256_map(packed)
    assert packed.get_parameter("lm_head.weight") is packed.get_parameter("wte.weight")

    lease = cast("MmapLease | None", getattr(packed, "_aypk_mmap_lease", None))
    assert lease is not None
    assert lease.active_count == 1

    # Verify bit-exact logits on a small prompt.
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    logits_ref = _forward_logits(ref, ids)
    logits_pack = _forward_logits(packed, ids)
    assert torch.equal(logits_ref, logits_pack)

    # Releasing the model + GC allows clean mmap unmap on Windows so cache file can be deleted.
    del packed, logits_pack
    gc.collect()
    lease.close()
    assert lease.active_count == 0
    report.output_path.unlink()
    assert not report.output_path.exists()


@pytest.mark.unit
def test_aypk_bit_exact_moe_coalesced_and_rht_lut3_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Split-2D MoE experts coalesce into AYPK01 bit-exact, and rht-lut3 packs INT32 + scales."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    ckpt = _write_tiny_qwen35_moe_checkpoint(tmp_path / "tiny_moe", dtype=torch.float32)

    pack_checkpoint(ckpt, compute_dtype=DType.FP32, quant_mode="none", fsync=False)
    dev = DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",))
    ref = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="off"), dev)
    packed = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="require"), dev)
    assert _param_sha256_map(ref) == _param_sha256_map(packed)

    lease = cast("MmapLease | None", getattr(packed, "_aypk_mmap_lease", None))
    assert lease is not None
    del packed
    gc.collect()
    lease.close()

    # Verify AYPK_LAYOUT_RHT_LUT3 layout code round-trips cleanly in the wire format, and that
    # offline rht-lut3 packing either succeeds (when RHT-LUT3 PR is merged) or fails clearly.
    out_q = tmp_path / "tiny_moe_rht_lut3.ayaka"
    from ayaka.layers.ffn.moe import StackedExperts

    if hasattr(StackedExperts, "quantize_to_lut3"):
        q_report = pack_checkpoint(
            ckpt, out_q, compute_dtype=DType.FP32, quant_mode="rht-lut3", fsync=False
        )
        assert q_report.quant_mode == "rht-lut3"
        with AypkFile(out_q) as reader:
            assert reader.metadata["quant_mode"] == "rht-lut3"
            rht_entries = [e for e in reader.tensors.values() if e.layout == AYPK_LAYOUT_RHT_LUT3]
            assert len(rht_entries) == 4
            assert all(e.dtype is DType.INT32 for e in rht_entries)
            assert all(reader.verify_crc32(name) for name in reader.tensors)
    else:
        with pytest.raises(ModelLoadError, match="rht-lut3"):
            pack_checkpoint(
                ckpt, out_q, compute_dtype=DType.FP32, quant_mode="rht-lut3", fsync=False
            )
        write_aypk(
            out_q,
            [("e.q", DType.INT32, (4,), AYPK_LAYOUT_RHT_LUT3, b"\x00" * 16)],
            source_sha256=b"\x33" * 32,
            fsync=False,
        )
        with AypkFile(out_q) as reader:
            assert reader.tensors["e.q"].layout == AYPK_LAYOUT_RHT_LUT3


@pytest.mark.unit
def test_pack_cache_auto_self_heals_corrupt_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`pack_cache='auto'` builds, reuses, and self-heals a corrupted cache without failing."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    ckpt = write_tiny_gpt2(tmp_path / "tiny_gpt2").directory
    dev = DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",))

    # First auto load creates cache automatically (background Tee-Pack).
    m1 = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="auto"), dev)
    h1 = getattr(m1, "_aypk_build_handle", None)
    if h1 is not None:
        h1.wait(timeout=10.0)
    cache_path, sha = aypk_cache_path(ckpt, compute_dtype=DType.FP32)
    assert cache_path.is_file()
    sha1 = _param_sha256_map(m1)
    del m1

    # Corrupt cache file: 'require' fails, while 'auto' falls back and repairs it.
    cache_path.write_bytes(b"CORRUPT!" * 16)
    with pytest.raises(ModelLoadError):
        load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="require"), dev)

    m2 = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="auto"), dev)
    h2 = getattr(m2, "_aypk_build_handle", None)
    if h2 is not None:
        h2.wait(timeout=10.0)
    assert _param_sha256_map(m2) == sha1
    with AypkFile(cache_path, expected_source_sha256=sha) as repaired:
        assert len(repaired.tensors) > 0
    del m2


@pytest.mark.unit
def test_cli_ayaka_pack_subcommand_and_pack_cache_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI parses `--pack-cache` and executes `ayaka pack` end-to-end."""
    args = build_parser().parse_args(["run", "some/model", "--pack-cache", "auto"])
    assert args.pack_cache == "auto"

    ckpt = write_tiny_gpt2(tmp_path / "cli_gpt2").directory
    out = tmp_path / "cli_out.ayaka"
    rc = cli_main(["pack", str(ckpt), "--dtype", "fp32", "--out", str(out), "--no-fsync"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "packed" in (captured.out + captured.err)
    assert out.is_file()
    with AypkFile(out) as reader:
        assert reader.metadata["compute_dtype"] == "fp32"


@pytest.mark.gpu
def test_aypk_zero_copy_moe_offload_staging_ring_bit_exact_on_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mapped experts give the logits of pageable ones, both through the staging ring on CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cuda_cache"))
    ckpt = _write_tiny_qwen35_moe_checkpoint(
        tmp_path / "cuda_moe",
        num_layers=2,
        num_experts=8,
        hidden_size=128,
        moe_intermediate_size=128,
        dtype=torch.float16,
        num_shards=2,
    )
    pack_checkpoint(ckpt, compute_dtype=DType.FP16, fsync=False)
    dev = DeviceConfig(device="cuda", dtype=DType.FP16, backends=("torch",))

    ref = load_model(
        ModelSourceConfig(str(ckpt), offline=True, pack_cache="off"),
        dev,
        offload_experts_to_cpu=True,
        expert_pin_mode="staging",
    )
    packed = load_model(
        ModelSourceConfig(str(ckpt), offline=True, pack_cache="require"),
        dev,
        offload_experts_to_cpu=True,
        expert_pin_mode="staging",
    )

    lease = cast("MmapLease | None", getattr(packed, "_aypk_mmap_lease", None))
    assert lease is not None
    assert lease.active_count == 1
    assert _param_sha256_map(ref) == _param_sha256_map(packed)

    # Verify host expert parameters on packed model are unpinned mmap-backed CPU tensors,
    # while non-expert weights live on CUDA.
    ref_pool = PagedExpertPool(
        slots=4,
        num_layers=2,
        num_experts=8,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.float16,
        device="cuda",
    )
    pack_pool = PagedExpertPool(
        slots=4,
        num_layers=2,
        num_experts=8,
        hidden_size=128,
        intermediate_size=128,
        dtype=torch.float16,
        device="cuda",
    )

    def _attach_pools(
        ref_m: CausalLM,
        pack_m: CausalLM,
        r_pool: PagedExpertPool,
        p_pool: PagedExpertPool,
    ) -> None:
        ref_blocks = [m for m in ref_m.modules() if isinstance(m, MoEBlock)]
        pack_blocks = [m for m in pack_m.modules() if isinstance(m, MoEBlock)]
        for layer_idx, (m_ref, m_pack) in enumerate(zip(ref_blocks, pack_blocks, strict=True)):
            assert m_pack.experts.gate_up_proj.device.type == "cpu"
            assert not m_pack.experts.gate_up_proj.is_pinned()
            assert m_pack.gate.weight.device.type == "cuda"
            m_ref.attach_paged_pool(r_pool, layer_id=layer_idx)
            m_pack.attach_paged_pool(p_pool, layer_id=layer_idx)

    _attach_pools(ref, packed, ref_pool, pack_pool)

    # Forward both models on CUDA and verify bit-exact logits!
    ids = torch.tensor([1, 5, 9, 13, 17, 21], dtype=torch.long, device="cuda")
    logits_ref = _forward_logits(ref, ids)
    logits_pack = _forward_logits(packed, ids)
    torch.cuda.synchronize()
    assert torch.equal(logits_ref, logits_pack)

    del packed, pack_pool, logits_pack
    gc.collect()
    lease.close()
    assert lease.active_count == 0


def _write_tiny_fp8_moe_checkpoint(directory: Path) -> Path:
    """The layout of Qwen3.6-35B-A3B-FP8: block FP8 experts and projections, 16-bit gates."""
    from ayaka.configs.model import ModelConfig
    from ayaka.weights.quant import read_quant_format

    directory.mkdir(parents=True, exist_ok=True)
    layers = 2
    gates = [f"model.language_model.layers.{i}.mlp.gate" for i in range(layers)]
    raw: dict[str, Any] = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": {
            "vocab_size": 128,
            "hidden_size": 128,
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "hidden_act": "silu",
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "layer_types": ["full_attention"] * layers,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
        },
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head", *gates],
        },
    }
    model = Qwen3_5MoeForConditionalGeneration(
        ModelConfig.from_hf_config(raw),
        ops=load_backend(["torch"], device="cpu", dtype=DType.BF16),
        dtype=DType.BF16,
        quant=read_quant_format(raw),
        device="meta",
    )
    generator = torch.Generator().manual_seed(11)
    entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for spec in model.checkpoint_specs():
        value = torch.randn(spec.shape, generator=generator) * 0.2
        token = "F32"
        if spec.dtype is DType.FP8_E4M3:
            value, token = value.to(torch.float8_e4m3fn), "F8_E4M3"
        elif spec.name.endswith("weight_scale"):
            value = value.abs()
        payload = value.contiguous().view(torch.uint8).numpy().tobytes()
        name = spec.name.replace("weight_scale", "weight_scale_inv")
        entries[name] = (token, tuple(value.shape), payload)
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    write_safetensors(directory / "model.safetensors", entries)
    return directory


@pytest.mark.unit
def test_ayaka_pack_writes_the_file_a_paged_fp8_engine_looks_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ayaka pack`` then ``pack_cache="require"``: same key, experts still 8 bit, same weights."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    source = _write_tiny_fp8_moe_checkpoint(tmp_path / "ckpt")
    device = DeviceConfig(device="cpu", dtype=DType.BF16)
    expected = load_model(
        ModelSourceConfig(str(source), offline=True), device, offload_experts_to_cpu=True
    )
    report = pack_checkpoint(source, compute_dtype=DType.BF16)
    packed = load_model(
        ModelSourceConfig(str(source), offline=True, pack_cache="require"),
        device,
        offload_experts_to_cpu=True,
    )
    assert _param_sha256_map(packed) == _param_sha256_map(expected)
    scales = {n: b for n, b in expected.named_buffers() if n.endswith("_scale")}
    assert scales
    restored = dict(packed.named_buffers())
    mod: Any = None
    e_scales: Any = None
    for prefix, mod in packed.named_modules():
        if isinstance(mod, MoEBlock) and mod.experts.host_slab is not None:
            e_scales = mod.expert_scales()
            if e_scales is not None:
                restored[f"{prefix}.experts.gate_up_scale"] = e_scales[0].reshape(
                    -1, e_scales[0].shape[-1]
                )
                restored[f"{prefix}.experts.down_scale"] = e_scales[1].reshape(
                    -1, e_scales[1].shape[-1]
                )
    assert all(torch.equal(restored[name], scale) for name, scale in scales.items())
    expert_bytes = sum(p.nbytes for n, p in expected.named_parameters() if ".experts." in n)
    expert_values = sum(p.numel() for n, p in expected.named_parameters() if ".experts." in n)
    assert expert_bytes == expert_values  # one byte each: not expanded to 16 bits
    assert report.source_sha256_hex[:24] == report.output_path.stem
    lease = cast("Any", packed)._aypk_mmap_lease
    del packed, restored, mod, e_scales
    gc.collect()
    lease.close()


@pytest.mark.unit
def test_packing_holds_one_tensor_at_a_time(tmp_path: Path) -> None:
    """A 35 GB model is packed on a host that has no second 35 GB."""
    import tracemalloc

    count, size = 24, 2**20
    produced: list[str] = []

    def payload(name: str) -> bytes:
        produced.append(name)
        return bytes(size)

    tracemalloc.start()
    try:
        write_aypk(
            tmp_path / "big.ayaka",
            [
                (f"t{i}", DType.UINT8, (size,), AYPK_LAYOUT_ROW_MAJOR, lambda i=i: payload(f"t{i}"))
                for i in range(count)
            ],
            source_sha256=bytes(32),
            fsync=False,
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert produced == [f"t{i}" for i in range(count)]
    assert peak < 4 * size
    with AypkFile(tmp_path / "big.ayaka") as packed:
        assert len(packed.tensors) == count
        assert bytes(packed.read("t7")) == bytes(size)


@pytest.mark.unit
def test_corrupt_pack_fallback_rebuilds_via_on_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Corrupt AYPK01 fallback must rebuild via _on_meta so mixed/GPTQ checkpoints still load."""
    import ayaka.model_loader.loader as loader_mod

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    ckpt = write_tiny_gpt2(tmp_path / "tiny_gpt2").directory
    dev = DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",))
    cache_path, _ = aypk_cache_path(ckpt, compute_dtype=DType.FP32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(b"CORRUPT!" * 16)

    calls = 0
    orig_on_meta = loader_mod._on_meta

    def _spy_on_meta(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_on_meta(*args, **kwargs)

    monkeypatch.setattr(loader_mod, "_on_meta", _spy_on_meta)
    model = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="auto"), dev)
    assert calls == 2
    del model
    gc.collect()


@pytest.mark.unit
@pytest.mark.parametrize("residency", ["resident", "mmap"])
def test_a_pack_replaced_after_its_header_was_read_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, residency: Any
) -> None:
    """The bytes have to come from the file whose table was checked, whatever ``pack_verify`` is."""
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    ckpt = write_tiny_gpt2(tmp_path / "tiny_gpt2").directory
    dev = DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",))
    path = pack_checkpoint(ckpt, compute_dtype=DType.FP32, fsync=False).output_path
    other = tmp_path / "other.ayaka"
    other.write_bytes(path.read_bytes())
    before = path.stat().st_mtime_ns
    os.utime(other, ns=(before, before + 10**9))
    read_header = AypkFile.__init__

    def replaced_after(self: AypkFile, *args: Any, **kwargs: Any) -> None:
        read_header(self, *args, **kwargs)
        if other.exists():
            other.replace(path)

    monkeypatch.setattr(AypkFile, "__init__", replaced_after)
    source = ModelSourceConfig(str(ckpt), offline=True, pack_cache="require", pack_verify="header")
    with pytest.raises(ModelLoadError, match="changed"):
        load_model(source, dev, weight_residency=residency)
    assert load_model(source, dev, weight_residency=residency) is not None
