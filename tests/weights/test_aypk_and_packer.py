"""Tests for AYPK01 local packed cache, zero-copy mmap loading, and `ayaka pack` CLI."""

from __future__ import annotations

import gc
import hashlib
import json
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from safetensors.torch import save_file

from ayaka.configs.device import DeviceConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.errors import ModelLoadError
from ayaka.core.types import ForwardMode
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.entrypoints.cli.command import main as cli_main
from ayaka.kvcache.storage.pool import KVPool
from ayaka.kvcache.storage.spec import KVGroup
from ayaka.layers.context import ForwardContext
from ayaka.layers.ffn.moe import MoEBlock
from ayaka.memory.expert_pool import PagedExpertPool
from ayaka.model_loader.loader import load_model
from ayaka.model_loader.packer import aypk_cache_path, pack_checkpoint
from ayaka.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
from ayaka.ops.backend import load_backend
from ayaka.utils.dtypes import DType
from ayaka.weights.aypk import (
    AYPK_ALIGNMENT,
    AYPK_LAYOUT_RHT_LUT3,
    AYPK_LAYOUT_ROW_MAJOR,
    AypkFile,
    write_aypk,
)
from tiny_model import write_tiny_gpt2

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.models.base import CausalLM
    from ayaka.utils.mmap_utils import MmapLease


def _write_tiny_qwen35_moe_checkpoint(
    directory: Path,
    *,
    num_layers: int = 2,
    num_experts: int = 4,
    hidden_size: int = 128,
    moe_intermediate_size: int = 128,
    dtype: torch.dtype = torch.float32,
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

    tensors: dict[str, torch.Tensor] = {}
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
    shards: list[dict[str, torch.Tensor]] = [{} for _ in range(num_shards)]
    weight_map: dict[str, str] = {}
    for idx, key in enumerate(keys):
        shard_idx = idx % num_shards
        fname = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        shards[shard_idx][key] = tensors[key]
        weight_map[key] = fname
    for shard_idx, shard in enumerate(shards):
        fname = f"model-{shard_idx + 1:05d}-of-{num_shards:05d}.safetensors"
        save_file(shard, str(directory / fname))
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return directory


def _param_sha256_map(model: torch.nn.Module) -> dict[str, str]:
    result: dict[str, str] = {}
    for name, p in model.named_parameters():
        raw = p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        result[name] = hashlib.sha256(raw).hexdigest()
    return result


def _forward_logits(model: CausalLM, ids: torch.Tensor) -> torch.Tensor:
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

    # First auto load creates cache automatically.
    m1 = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="auto"), dev)
    cache_path, sha = aypk_cache_path(ckpt, compute_dtype=DType.FP32)
    assert cache_path.is_file()
    sha1 = _param_sha256_map(m1)
    del m1

    # Corrupt cache file: 'require' fails, while 'auto' falls back and repairs it.
    cache_path.write_bytes(b"CORRUPT!" * 16)
    with pytest.raises(ModelLoadError):
        load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="require"), dev)

    m2 = load_model(ModelSourceConfig(str(ckpt), offline=True, pack_cache="auto"), dev)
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
    """Zero-copy mmap host experts + staging ring match pinned safetensors bit-exact on CUDA."""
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
    )
    packed = load_model(
        ModelSourceConfig(str(ckpt), offline=True, pack_cache="require"),
        dev,
        offload_experts_to_cpu=True,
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
