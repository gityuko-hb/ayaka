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
from ayaka.model_loader.loader import _should_pin_host_experts, load_model  # noqa: E402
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
def test_expert_pin_mode_policy_thresholds() -> None:
    gib = 2**30
    assert _should_pin_host_experts(4 * gib, False, "all") is False
    assert _should_pin_host_experts(35 * gib, True, "all") is True
    assert _should_pin_host_experts(1 * gib, True, "staging") is False
    # 35 GiB MoE automatically avoids upfront cudaHostAlloc in "auto" mode.
    assert _should_pin_host_experts(35 * gib, True, "auto") is False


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
