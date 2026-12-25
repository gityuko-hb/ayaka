"""Wave 5 tests: EngineConfig/CLI wiring for SealKV, PagedExpertPool, SplitGatedMLP, and L3 Disk."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from ayaka.configs.cache import CacheConfig  # noqa: E402
from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.engine import EngineConfig  # noqa: E402
from ayaka.configs.host_memory import HostMemoryConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ConfigError  # noqa: E402
from ayaka.engine._plan_helpers import resolve_kv_codec  # noqa: E402
from ayaka.engine.memory_setup import configure_disk_kv, configure_weight_offload  # noqa: E402
from ayaka.entrypoints.cli._flags import build_parser  # noqa: E402
from ayaka.entrypoints.cli.command import _engine_config, main  # noqa: E402
from ayaka.entrypoints.console import EXIT_USAGE  # noqa: E402
from ayaka.layers.ffn.dense import GatedMLP, SplitGatedMLP  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


class _TinyMoEContainer(nn.Module):
    def __init__(self, ops: Any, *, dtype: Any, device: str) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                MoEBlock(
                    32,
                    48,
                    6,
                    2,
                    renormalize=True,
                    ops=ops,
                    dtype=dtype,
                    device=device,
                    layer_id=idx,
                )
                for idx in range(2)
            ]
        )

    def forward(self, x: Any) -> Any:
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


class _TinyDenseContainer(nn.Module):
    def __init__(self, ops: Any, *, dtype: Any, device: str) -> None:
        super().__init__()
        self.ffn0 = GatedMLP(32, 64, activation="silu", ops=ops, dtype=dtype, device=device)
        self.ffn1 = GatedMLP(32, 64, activation="gelu", ops=ops, dtype=dtype, device=device)

    def forward(self, x: Any) -> Any:
        return self.ffn1(self.ffn0(x))


def test_sealkv_codec_config_and_resolution() -> None:
    src = ModelSourceConfig("dummy/model")
    for mode in ("sealkv_k4v4", "sealkv_k4v2", "sealkv_k2v2"):
        cfg_cuda = EngineConfig(
            source=src,
            device=DeviceConfig(device="cuda", dtype=DType.BF16, backends=("cuda", "torch")),
            cache=CacheConfig(kv_dtype=mode),
        )
        codec, scale = resolve_kv_codec(cfg_cuda)
        assert codec == mode
        assert scale == 1.0

        cfg_cpu = EngineConfig(
            source=src,
            device=DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",)),
            cache=CacheConfig(kv_dtype=mode),
        )
        with pytest.raises(ConfigError) as exc_info:
            resolve_kv_codec(cfg_cpu)
        assert exc_info.value.code == "SEALKV_UNSUPPORTED"


def test_host_memory_config_wave5_validation() -> None:
    cfg = HostMemoryConfig(
        enabled=True,
        host_codec="wht_int4",
        disk_kv_dir="l3_cache",
        disk_kv_max_mb=4096,
        paged_expert_slots=16,
        paged_expert_lookahead=2,
        paged_expert_host_threads=3,
        expert_host_compute_max_rows=2,
        mlp_vram_fraction=0.75,
        mlp_stream_chunks=4,
    )
    assert cfg.paged_expert_slots == 16
    assert cfg.paged_expert_lookahead == 2
    assert cfg.paged_expert_host_threads == 3
    assert cfg.mlp_vram_fraction == 0.75
    assert cfg.disk_kv_dir == "l3_cache"

    with pytest.raises(ConfigError):
        HostMemoryConfig(mlp_vram_fraction=1.5)
    with pytest.raises(ConfigError, match="paged_expert_slots"):
        HostMemoryConfig(paged_expert_lookahead=1)
    with pytest.raises(ConfigError, match="paged_expert_slots"):
        HostMemoryConfig(paged_expert_host_threads=1)
    with pytest.raises(ConfigError):
        HostMemoryConfig(disk_kv_dir="   ")


def test_configure_weight_offload_and_disk_kv_cpu(tmp_path: Path) -> None:
    torch.manual_seed(11)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    x = torch.randn(4, 32)

    # 1. MoE -> PagedExpertPool exact parity
    moe = _TinyMoEContainer(ops, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(0.0, 0.1)
    y_moe_ref = moe(x).clone()

    cfg_moe = EngineConfig(
        source=ModelSourceConfig("dummy/moe"),
        host_memory=HostMemoryConfig(
            paged_expert_slots=4,
            expert_host_compute_max_rows=2,
            disk_kv_dir=str(tmp_path / "l3"),
            disk_kv_max_mb=64,
        ),
    )
    handles = configure_weight_offload(moe, cfg_moe, ops=ops, device="cpu")
    assert handles.paged_expert_pool is not None
    assert handles.paged_moe_layers == 2
    assert handles.split_mlp_layers == 0
    assert torch.allclose(moe(x), y_moe_ref, atol=1e-5, rtol=1e-5)

    # 2. L3 DiskKVStore attached cleanly via configure_disk_kv
    disk_store = configure_disk_kv(cfg_moe)
    assert disk_store is not None
    digest = b"\x01" * 16
    payload = b"ayaka-wave5-kv-block" * 256
    assert disk_store.put_block(digest, payload) is True
    assert disk_store.get_block(digest) == payload

    # 3. Dense GatedMLP -> SplitGatedMLP exact parity (preserving silu + gelu)
    dense = _TinyDenseContainer(ops, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        for p in dense.parameters():
            p.normal_(0.0, 0.1)
    y_dense_ref = dense(x).clone()

    cfg_dense = EngineConfig(
        source=ModelSourceConfig("dummy/dense"),
        host_memory=HostMemoryConfig(mlp_vram_fraction=0.5, mlp_stream_chunks=2),
    )
    dense_handles = configure_weight_offload(dense, cfg_dense, ops=ops, device="cpu")
    assert dense_handles.split_mlp_layers == 2
    assert isinstance(dense.ffn0, SplitGatedMLP)
    assert isinstance(dense.ffn1, SplitGatedMLP)
    assert dense.ffn0.activation == "silu"
    assert dense.ffn1.activation == "gelu"
    assert torch.allclose(dense(x), y_dense_ref, atol=1e-5, rtol=1e-5)


def test_cli_flags_and_removed_flags_fail_fast(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "dummy/model",
            "--device",
            "cuda",
            "--dtype",
            "bf16",
            "--backends",
            "cuda,torch",
            "--kv-dtype",
            "fp8",
            "--host-kv",
            "--host-kv-codec",
            "wht_int4",
            "--disk-kv-dir",
            str(tmp_path),
            "--disk-kv-max-mb",
            "512",
            "--disk-kv-tenant-max-mb",
            "128",
            "--disk-kv-ttl-seconds",
            "120.5",
            "--disk-kv-fsync",
            "--paged-expert-slots",
            "16",
            "--paged-expert-lookahead",
            "2",
            "--paged-expert-host-threads",
            "3",
            "--mlp-vram-fraction",
            "0.75",
            "--scheduler-backend",
            "rust",
            "--speculative",
            "suffix",
            "--spec-controller",
            "dspark_gdn",
        ]
    )
    cfg = _engine_config(args)
    assert cfg.cache.kv_dtype == "fp8"
    assert cfg.host_memory.enabled is True
    assert cfg.host_memory.host_codec == "wht_int4"
    assert cfg.host_memory.disk_kv_dir == str(tmp_path)
    assert cfg.host_memory.disk_kv_max_mb == 512
    assert cfg.host_memory.disk_kv_tenant_max_mb == 128
    assert cfg.host_memory.disk_kv_ttl_seconds == 120.5
    assert cfg.host_memory.disk_kv_fsync
    assert cfg.host_memory.paged_expert_slots == 16
    assert cfg.host_memory.paged_expert_lookahead == 2
    assert cfg.host_memory.paged_expert_host_threads == 3
    assert cfg.host_memory.mlp_vram_fraction == 0.75
    assert cfg.scheduler.backend == "rust"
    assert cfg.speculative.enabled is True
    assert cfg.speculative.method == "suffix"
    assert cfg.speculative.controller == "dspark_gdn"

    # Removed flags must fail fast at CLI entry with EXIT_USAGE.
    assert main(["run", "dummy/model", "--kv-fp8"]) == EXIT_USAGE
    assert main(["run", "dummy/model", "--disable-cuda-graph"]) == EXIT_USAGE


@pytest.mark.gpu
def test_configure_weight_offload_cuda_live_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(33)
    ops = load_backend(("cuda", "torch"), device="cuda", dtype=DType.BF16, cuda_graph=True)
    x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)

    moe = _TinyMoEContainer(ops, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(0.0, 0.1)
    y_moe_ref = moe(x).clone()

    cfg_moe = EngineConfig(
        source=ModelSourceConfig("dummy/moe"),
        device=DeviceConfig(device="cuda", dtype=DType.BF16, backends=("cuda", "torch")),
        host_memory=HostMemoryConfig(paged_expert_slots=6, expert_host_compute_max_rows=1),
    )
    handles = configure_weight_offload(moe, cfg_moe, ops=ops, device="cuda")
    assert handles.paged_expert_pool is not None
    assert handles.paged_moe_layers == 2
    assert torch.allclose(moe(x), y_moe_ref, atol=2e-2, rtol=2e-2)

    dense = _TinyDenseContainer(ops, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for p in dense.parameters():
            p.normal_(0.0, 0.1)
    y_dense_ref = dense(x).clone()

    cfg_dense = EngineConfig(
        source=ModelSourceConfig("dummy/dense"),
        device=DeviceConfig(device="cuda", dtype=DType.BF16, backends=("cuda", "torch")),
        host_memory=HostMemoryConfig(mlp_vram_fraction=0.5, mlp_stream_chunks=2),
    )
    d_handles = configure_weight_offload(dense, cfg_dense, ops=ops, device="cuda")
    assert d_handles.split_mlp_layers == 2
    assert torch.allclose(dense(x), y_dense_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [([], None), (["auto"], None), (["on"], True), (["off"], False)],
)
def test_embed_offload_flag_reaches_the_host_memory_config(
    flags: list[str], expected: bool | None
) -> None:
    given = ["--embed-offload", *flags] if flags else []
    cfg = _engine_config(build_parser().parse_args(["run", "dummy/model", *given]))
    assert cfg.host_memory.offload_embed_to_host is expected
