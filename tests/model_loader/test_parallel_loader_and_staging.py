"""Tests for PR 2: MmapLease, parallel multi-shard streaming (bit-exact), and PinnedStagingRing."""

from __future__ import annotations

import hashlib
import mmap
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.utils.dtypes import DType
from ayaka.utils.mmap_utils import MmapLease, advise_sequential, advise_willneed

torch: Any = pytest.importorskip("torch")

from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.model_loader import loader  # noqa: E402
from ayaka.model_loader.loader import load_model, should_pin_host_experts  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from gpt2_support import hf_state, tiny_config, write_checkpoint  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


def _model_sha256(model: Any) -> dict[str, str]:
    digests: dict[str, str] = {}
    for name, param in sorted(model.named_parameters()):
        raw = param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
    return digests


def _write_sharded_gpt2(directory: Path, num_shards: int = 4) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    cfg = tiny_config()
    write_checkpoint(directory, hf_state(cfg, seed=42), cfg, shards=num_shards)
    return directory


@pytest.mark.unit
def test_mmap_utils_and_lease_lifecycle(tmp_path: Path) -> None:
    p = tmp_path / "sample.bin"
    p.write_bytes(b"\x01\x02\x03\x04" * 1024)
    lease = MmapLease()
    with p.open("rb") as fh:
        mapping = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    # Must never raise on Windows or Linux.
    assert isinstance(advise_sequential(mapping), bool)
    assert isinstance(advise_willneed(mapping, 0, 4096), bool)
    lease.add(mapping)
    assert lease.active_count == 1
    assert not lease.closed
    lease.close()
    assert lease.closed
    assert lease.active_count == 0
    lease.close()  # idempotent
    with pytest.raises(ValueError, match="closed"):
        lease.add(mapping)


@pytest.mark.unit
def test_parallel_sharded_load_is_bit_exact_with_single_worker(tmp_path: Path) -> None:
    ckpt = _write_sharded_gpt2(tmp_path / "gpt2_4shards", num_shards=4)
    src = ModelSourceConfig(str(ckpt), offline=True)
    dev = DeviceConfig(device="cpu", dtype=DType.FP32)

    m_seq = load_model(src, dev, max_workers=1)
    m_par = load_model(src, dev, max_workers=4)

    assert _model_sha256(m_seq) == _model_sha256(m_par)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("available", "total", "experts", "pinned"),
    [
        (50, 52, 30, True),  # Qwen3.6-35B-A3B-FP8 on a 52 GiB host
        (29, 32, 30, False),  # the same model does not fit a 32 GiB host
        (500, 40, 30, False),  # a container: the host has the RAM, its limit does not
        (10, 52, 7, False),  # little of a large host is free
        (None, None, 7, True),  # the host does not report its RAM
        (None, None, 30, False),
    ],
)
def test_auto_pins_the_experts_the_host_has_room_for(
    monkeypatch: pytest.MonkeyPatch,
    available: int | None,
    total: int | None,
    experts: int,
    pinned: bool,
) -> None:
    gib = 2**30
    monkeypatch.setattr(loader, "host_available_bytes", lambda: available and available * gib)
    monkeypatch.setattr(loader, "host_total_ram_bytes", lambda: total and total * gib)
    assert should_pin_host_experts(experts * gib, True, "auto") is pinned
    assert should_pin_host_experts(experts * gib, True, "all") is True
    assert should_pin_host_experts(experts * gib, True, "staging") is False
    assert should_pin_host_experts(experts * gib, False, "all") is False


@pytest.mark.gpu
def test_paged_expert_pool_staging_ring_bit_exact_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    torch.manual_seed(99)
    ops = load_backend(("torch",), device="cuda", dtype=DType.FP16)
    num_layers, num_experts, top_k, hidden, inter = 2, 12, 4, 64, 128

    blocks_pinned = [
        MoEBlock(
            hidden,
            inter,
            num_experts,
            top_k,
            renormalize=True,
            ops=ops,
            dtype=torch.float16,
            device="cuda",
            layer_id=i,
        )
        for i in range(num_layers)
    ]
    blocks_pageable = [
        MoEBlock(
            hidden,
            inter,
            num_experts,
            top_k,
            renormalize=True,
            ops=ops,
            dtype=torch.float16,
            device="cuda",
            layer_id=i,
        )
        for i in range(num_layers)
    ]
    with torch.no_grad():
        for bp, bu in zip(blocks_pinned, blocks_pageable, strict=True):
            for pp, pu in zip(bp.parameters(), bu.parameters(), strict=True):
                pp.normal_(0.0, 0.05)
                pu.copy_(pp)

    # Small capacity (6 slots for 24 total experts) forces frequent misses & evictions.
    pool_pinned = PagedExpertPool(
        slots=6,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        dtype=torch.float16,
        device="cuda",
        host_compute_max_rows=0,
    )
    pool_staged = PagedExpertPool(
        slots=6,
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size=inter,
        dtype=torch.float16,
        device="cuda",
        host_compute_max_rows=0,
    )
    for i in range(num_layers):
        blocks_pinned[i].attach_paged_pool(pool_pinned, layer_id=i, pin_host=True)
        blocks_pageable[i].attach_paged_pool(pool_staged, layer_id=i, pin_host=False)
        assert not blocks_pageable[i].experts.gate_up_proj.is_pinned()

    # Run 32 multi-row steps to stress-test ring wrap-around, async DMA, and evictions.
    for step in range(32):
        x = torch.randn((3, hidden), dtype=torch.float16, device="cuda") * 0.2
        yp = x
        ys = x
        for i in range(num_layers):
            yp = blocks_pinned[i](yp)
            ys = blocks_pageable[i](ys)
        torch.cuda.synchronize()
        assert torch.equal(yp, ys), f"mismatch at step {step}: max diff={(yp - ys).abs().max()}"

    assert pool_staged.stats().staged_copies > 0
    assert 0 < pool_staged.staging_ring_bytes <= 96 * 2**20


@pytest.mark.unit
def test_the_pin_decision_is_taken_before_the_experts_fill_the_ram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The RAM the experts take must not count against them when the pool packs them."""
    from ayaka.configs.model import ModelConfig
    from ayaka.models.registry import resolve_model

    raw = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "layer_types": ["full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
        },
    }
    config = ModelConfig.from_hf_config(raw)
    ops = load_backend(("torch",), device="cpu", dtype=DType.BF16)
    experts_bytes = 4 * 3 * 128 * 128 * 2
    seen: list[int] = []

    def decide(total: int, target_is_cuda: bool, mode: str) -> bool:
        seen.append(total)
        return mode == "all"

    monkeypatch.setattr(loader, "should_pin_host_experts", decide)
    for mode in ("all", "staging"):
        model = resolve_model(config.architecture)(
            config, ops=ops, dtype=DType.BF16, device="meta", quant=None
        )
        loader._materialize_model(
            model,
            torch.device("meta"),
            offload_experts_to_cpu=True,
            offload_dense_mlp_to_cpu=False,
            expert_pin_mode=mode,
        )
        [block] = [m for m in model.modules() if isinstance(m, MoEBlock)]
        assert block.experts.page_lock is (mode == "all")
    assert seen == [experts_bytes, experts_bytes]
