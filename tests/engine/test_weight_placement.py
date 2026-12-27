"""The memory a placement is planned with, what it does not combine with, and how it is shown."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Final

import pytest

from ayaka.configs.cache import CacheConfig
from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.configs.speculative import SpeculativeConfig
from ayaka.core.errors import CapacityError, ConfigError
from ayaka.core.types import KVLayoutKind
from ayaka.engine import weight_placement
from ayaka.engine._plan_helpers import compute_budget
from ayaka.engine.weight_placement import (
    check_host_room,
    host_room_bytes,
    host_rows_for,
    place_weights,
    placement_config,
    read_ranking,
)
from ayaka.entrypoints.cli import _plan
from ayaka.entrypoints.cli._plan import shortfall_lines, shortfall_of
from ayaka.entrypoints.cli.command import _parse_rows_flag
from ayaka.kvcache.storage.spec import KVGroup, KVSpec
from ayaka.memory.placement import WeightAccess, WeightSlice, WeightTier, WeightUnit
from ayaka.scheduler.roofline import HardwareProfile
from ayaka.utils import host_info
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

MIB: Final = 2**20
PLACED: Final = HostMemoryConfig(weight_placement="auto")


def _config(**fields: Any) -> EngineConfig:
    defaults: dict[str, Any] = {
        "source": ModelSourceConfig("model"),
        "device": DeviceConfig(device="cuda", dtype=DType.BF16),
        "host_memory": PLACED,
    }
    return EngineConfig(**(defaults | fields))


def _units(experts: int = 0, blocks: int = 0, size: int = 6 * MIB) -> list[WeightUnit]:
    def unit(access: WeightAccess, name: str, nbytes: int, layer: int, index: int) -> WeightUnit:
        return WeightUnit(name, access, (WeightSlice(name, 0, 1, nbytes),), layer, index)

    return [
        unit(WeightAccess.ALWAYS, "head", 10 * MIB, 0, 0),
        *(unit(WeightAccess.BLOCK, f"mlp.{i}", size, i, 0) for i in range(blocks)),
        *(unit(WeightAccess.ROUTED, f"e.{i}", size, i % 4, i // 4) for i in range(experts)),
    ]


@pytest.mark.parametrize(
    ("fields", "clash"),
    [
        ({"paged_expert_slots": 8}, "paged_expert_slots"),
        ({"mlp_vram_fraction": 0.5}, "mlp_vram_fraction"),
        ({"offload_embed_to_host": True}, "offload_embed_to_host"),
        ({"enabled": True}, "host KV"),
    ],
)
def test_manual_offload_and_a_placement_do_not_combine(fields: Any, clash: str) -> None:
    with pytest.raises(ConfigError, match=clash):
        HostMemoryConfig(weight_placement="auto", **fields)
    HostMemoryConfig(**fields)


@pytest.mark.parametrize(
    ("fields", "clash"),
    [
        ({"device": DeviceConfig(device="cpu")}, "needs a GPU"),
        ({"speculative": SpeculativeConfig(enabled=True)}, "speculative"),
        ({"source": ModelSourceConfig("model", pack_cache="auto")}, "pack_cache"),
    ],
)
def test_what_a_placement_cannot_run_with_is_refused(fields: Any, clash: str) -> None:
    with pytest.raises(ConfigError, match=clash):
        _config(**fields)


def test_the_file_tier_needs_a_placement() -> None:
    with pytest.raises(ConfigError, match="weight_placement"):
        HostMemoryConfig(weight_file_tier=True)


def test_a_configuration_without_a_placement_is_left_alone() -> None:
    config = _config(host_memory=HostMemoryConfig())
    assert placement_config(config) is config
    assert config.device.uses_cuda_graph


def test_a_captured_graph_cannot_wait_for_a_dense_layer() -> None:
    graphs = _config(device=DeviceConfig(device="cuda", dtype=DType.BF16, cuda_graph=True))
    limits = {"device_bytes": 150 * MIB, "host_bytes": 1_000 * MIB}
    assert place_weights(graphs, _units(experts=64), **limits).staging.routed_slots
    with pytest.raises(ConfigError, match="no-cuda-graph"):
        place_weights(graphs, _units(blocks=64), **limits)
    assert place_weights(_config(), _units(blocks=64), **limits).staging.block_buffers == 2


def test_a_placement_runs_one_request_unless_told_more() -> None:
    config = placement_config(_config())
    assert config.scheduler.max_running == 1
    assert placement_config(config) == config
    more = _config(scheduler=SchedulerConfig(max_running=3))
    assert placement_config(more).scheduler.max_running == 3


def test_the_budget_gives_weights_what_the_cache_floor_leaves() -> None:
    spec = KVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=32,
        block_size=16,
        dtype=DType.BF16,
        layout=KVLayoutKind.NHD,
    )
    group = KVGroup((0, 1), spec)
    config = _config(
        cache=CacheConfig(num_blocks=9, memory_ratio=0.5), scheduler=SchedulerConfig(max_running=1)
    )

    def movable(limit: int) -> Any:
        return compute_budget(
            config, (group,), None, 10 * MIB, 200 * MIB, 128, None, movable_bytes=limit
        )

    kv = 9 * spec.bytes_per_block() + spec.fixed_bytes()
    assert movable(1_000 * MIB).expert_bytes == 100 * MIB - 10 * MIB - kv
    assert movable(MIB).expert_bytes == MIB
    assert movable(0).expert_bytes == 0
    assert movable(1_000 * MIB).kv_blocks == (9,)


def test_the_error_says_how_to_allow_the_file() -> None:
    limits = {"device_bytes": 150 * MIB, "host_bytes": 170 * MIB}
    with pytest.raises(CapacityError, match="--weight-file-tier"):
        place_weights(_config(), _units(experts=64), **limits)
    allowed = _config(host_memory=replace(PLACED, weight_file_tier=True))
    plan = place_weights(allowed, _units(experts=64), **limits)
    assert plan.file_bytes > 0
    # A longer device shortfall is not something the file can help with.
    with pytest.raises(CapacityError, match="device memory") as caught:
        place_weights(_config(), _units(experts=64), device_bytes=MIB, host_bytes=170 * MIB)
    assert "--weight-file-tier" not in str(caught.value)


def test_the_room_is_read_again_before_the_load(monkeypatch: pytest.MonkeyPatch) -> None:
    free = 1_000 * MIB
    monkeypatch.setattr(weight_placement, "host_headroom_bytes", lambda: free)
    config = _config(host_memory=replace(PLACED, weight_ram_keep_mb=100))
    assert host_room_bytes(config) == 900 * MIB
    plan = place_weights(
        config, _units(experts=64), device_bytes=150 * MIB, host_bytes=host_room_bytes(config)
    )
    check_host_room(config, plan)
    # The rest of the machine may use an eighth of the 100 MiB that are kept for it.
    free = plan.host_total_bytes + 100 * MIB - 100 * MIB // 8
    check_host_room(config, plan)
    free -= 1
    with pytest.raises(CapacityError, match=r"short 1$"):
        check_host_room(config, plan)
    monkeypatch.setattr(weight_placement, "host_headroom_bytes", lambda: None)
    with pytest.raises(CapacityError, match="cannot read the free host RAM"):
        host_room_bytes(config)


def test_a_plan_that_fills_the_ram_survives_a_small_change_of_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    free = 270 * MIB
    monkeypatch.setattr(weight_placement, "host_headroom_bytes", lambda: free)
    config = _config(host_memory=replace(PLACED, weight_file_tier=True, weight_ram_keep_mb=100))
    plan = place_weights(
        config, _units(experts=64), device_bytes=150 * MIB, host_bytes=host_room_bytes(config)
    )
    assert plan.file_bytes > 0
    free -= 2 * MIB
    assert plan.host_total_bytes > host_room_bytes(config)
    check_host_room(config, plan)
    free = 80 * MIB  # less than what has to stay free: an eighth of it is no room for weights
    with pytest.raises(CapacityError, match=r"only 0 are left"):
        check_host_room(config, plan)


def test_a_container_that_read_a_checkpoint_still_has_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pages of a file count against a container's limit, but the kernel gives them back."""
    (tmp_path / "meminfo").write_text("MemTotal: 64 kB\nMemAvailable: 50 kB\n")
    monkeypatch.setattr(host_info, "_MEMINFO", tmp_path / "meminfo")
    monkeypatch.setattr(host_info, "_CGROUP_V2", tmp_path)
    monkeypatch.setattr(host_info, "_CGROUP_V1_MEM", tmp_path / "v1")
    assert host_info.host_headroom_bytes() == 50 * 1024  # no limit is known
    (tmp_path / "memory.max").write_text("40960\n")
    (tmp_path / "memory.current").write_text("36864\n")
    assert host_info.host_headroom_bytes() == 4096
    (tmp_path / "memory.stat").write_text("anon 4096\ninactive_file 20480\nactive_file 12288\n")
    assert host_info.host_headroom_bytes() == 36864
    (tmp_path / "memory.max").write_text("max\n")
    assert host_info.host_headroom_bytes() == 50 * 1024


def test_the_plan_shows_the_owners_and_the_copies() -> None:
    config = _config(host_memory=replace(PLACED, weight_file_tier=True))
    units = _units(experts=64, blocks=2)
    placement = place_weights(config, units, device_bytes=180 * MIB, host_bytes=200 * MIB)
    plan: Any = SimpleNamespace(
        host_room_bytes=200 * MIB, model_config=SimpleNamespace(experts_per_token=2)
    )
    report: Any = _plan._placement_report(plan, placement)
    experts = report["units"]["experts"]
    assert sum(experts.values()) == 64
    assert min(experts.values()) > 0
    assert report["units"]["dense_layers"] == {"device": 2, "host": 0, "file": 0}
    assert report["most_bytes_per_token"]["to_device"] == 4 * 2 * 6 * MIB
    assert report["staging"]["device_bytes"] == 16 * 6 * MIB
    text = "\n".join(_plan._placement_lines(plan, placement))
    assert "64 experts:" in text
    assert "16 expert slots of 6 MiB" in text
    assert "at most 48 MiB to the GPU per decoded token" in text


def test_a_host_shortfall_is_answered_with_host_remedies() -> None:
    error = CapacityError(
        "short", context={"what": "host RAM", "tier": "host", "need": 3, "have": 1, "short": 2}
    )
    text = "\n".join(shortfall_lines(shortfall_of(error)))
    assert "--weight-file-tier" in text
    assert "--weight-ram-keep-mb" in text


def _rates(link: float, memory: float, flops: float) -> HardwareProfile:
    return HardwareProfile(link, memory, memory, flops, 0.0)


@pytest.mark.parametrize(
    ("profile", "rows"),
    [
        # The copy takes 44.6 ms; the CPU needs 17.8 ms to read the layer and 2.14 ms per row.
        (_rates(12e9, 30e9, 250e9), 20),
        (_rates(12e9, 30e9, 10e9), 0),  # it reads fast but multiplies slowly
        (_rates(50e9, 30e9, 1e15), 0),  # the link is faster than the CPU can even read
        (_rates(1e9, 30e9, 1e15), 64),
    ],
)
def test_the_cpu_takes_the_rows_it_is_faster_at(profile: HardwareProfile, rows: int) -> None:
    assert host_rows_for(profile, 510 * MIB) == rows


@pytest.mark.parametrize(("raw", "rows"), [("0", 0), ("3", 3), ("auto", None)])
def test_the_rows_flag_takes_a_count_or_auto(raw: str, rows: int | None) -> None:
    assert _parse_rows_flag(raw) == rows


def test_rows_for_the_cpu_are_checked() -> None:
    with pytest.raises(ConfigError, match="mlp-host-rows"):
        _parse_rows_flag("many")
    with pytest.raises(ConfigError, match="weight_placement"):
        HostMemoryConfig(mlp_host_rows=1)
    with pytest.raises(ConfigError, match="weight_placement"):
        HostMemoryConfig(mlp_host_rows=None)


def test_a_ranking_file_decides_which_experts_the_device_owns(tmp_path: Path) -> None:
    path = tmp_path / "ranking.json"
    wanted = {"e.63": 9, "e.62": 8.5, "e.40": 1}
    path.write_text(json.dumps(wanted))
    config = _config(host_memory=replace(PLACED, expert_ranking=str(path)))
    limits = {"device_bytes": 150 * MIB, "host_bytes": 1_000 * MIB}
    plan = place_weights(config, _units(experts=64), **limits)
    owned = {unit.name for unit, _ in plan.select(WeightAccess.ROUTED, WeightTier.DEVICE)}
    assert wanted.keys() <= owned
    unranked = place_weights(_config(), _units(experts=64), **limits)
    assert "e.63" not in {
        unit.name for unit, _ in unranked.select(WeightAccess.ROUTED, WeightTier.DEVICE)
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[1]", "JSON object"),
        ('{"head": 1}', "'head' is not an expert"),
        ('{"e.1": "often"}', "must be finite"),
        ('{"e.1": true}', "must be finite"),
        ("{", "cannot read"),
    ],
)
def test_a_wrong_ranking_is_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "ranking.json"
    path.write_text(text)
    with pytest.raises(ConfigError, match=message):
        read_ranking(path, _units(experts=4))
    with pytest.raises(ConfigError, match="cannot read"):
        read_ranking(tmp_path / "absent.json", _units(experts=4))


def test_dense_fp8_gated_mlp_units_stream_and_skip_cpu_host_rows() -> None:
    import torch

    from ayaka.configs.model import ModelConfig
    from ayaka.engine.weight_placement import choose_host_rows
    from ayaka.layers.ffn.dense import GatedMLP
    from ayaka.layers.ffn.streamed import StreamedGatedMLP
    from ayaka.layers.quantization.fp8 import Fp8Method
    from ayaka.memory.staging import BlockStager
    from ayaka.memory.weight_store import WeightStore
    from ayaka.models.qwen3_5 import Qwen3_5ForConditionalGeneration
    from ayaka.ops.backend import load_backend
    from ayaka.utils.dtypes import DType
    from ayaka.weights.quant import QuantFormat

    quant = QuantFormat(
        producer="fp8",
        weight_dtype=DType.FP8_E4M3,
        scale_layout="block",
        block=(128, 128),
        scale_name="weight_scale_inv",
    )
    mcfg = ModelConfig.from_hf_config(
        {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "vocab_size": 64,
            "max_position_embeddings": 128,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "tie_word_embeddings": False,
        }
    )
    ops = load_backend(("torch",), device="cpu", dtype=DType.BF16)
    model = Qwen3_5ForConditionalGeneration(
        mcfg, ops=ops, dtype=DType.BF16, device="meta", quant=quant
    )
    units = model.weight_units()
    blocks = [u for u in units if u.access is WeightAccess.BLOCK]
    assert len(blocks) == 2
    assert len(blocks[0].slices) == 4
    assert [s.parameter for s in blocks[0].slices] == [
        "layers.0.mlp.gate_up_proj.weight",
        "layers.0.mlp.gate_up_proj.weight_scale",
        "layers.0.mlp.down_proj.weight",
        "layers.0.mlp.down_proj.weight_scale",
    ]
    # Resident vs StreamedGatedMLP parity on block-FP8 GatedMLP (CPU slice fallback)
    method = Fp8Method(quant)
    resident = GatedMLP(256, 256, bias=False, ops=ops, dtype=torch.bfloat16, quant=method)
    torch.manual_seed(0)
    gu_w = torch.randn(512, 256).clamp(-2, 2).to(torch.float8_e4m3fn)
    gu_s = torch.full((4, 2), 0.25, dtype=torch.float32)
    dn_w = torch.randn(256, 256).clamp(-2, 2).to(torch.float8_e4m3fn)
    dn_s = torch.full((2, 2), 0.25, dtype=torch.float32)
    assert resident.gate_up_proj.weight_scale is not None
    assert resident.down_proj.weight_scale is not None
    with torch.no_grad():
        resident.gate_up_proj.weight.copy_(gu_w)
        resident.gate_up_proj.weight_scale.copy_(gu_s)
        resident.down_proj.weight.copy_(dn_w)
        resident.down_proj.weight_scale.copy_(dn_s)

    plan = place_weights(
        _config(),
        blocks,
        device_bytes=blocks[0].slab_bytes,
        host_bytes=4 * blocks[0].slab_bytes,
    )
    assert plan.tiers[0] is WeightTier.HOST
    params = dict(model.named_parameters())
    store = WeightStore(plan, params)
    store.write_rows("layers.0.mlp.gate_up_proj.weight", 0, gu_w)
    store.write_rows("layers.0.mlp.gate_up_proj.weight_scale", 0, gu_s)
    store.write_rows("layers.0.mlp.down_proj.weight", 0, dn_w)
    store.write_rows("layers.0.mlp.down_proj.weight_scale", 0, dn_s)
    stager = BlockStager(
        store,
        [blocks[0].name],
        buffers=1,
        buffer_bytes=blocks[0].slab_bytes,
        device="cpu",
    )
    streamed = StreamedGatedMLP(resident, stager, 0, host_weights=store.host_views(blocks[0].name))
    x = torch.randn(3, 256, dtype=torch.bfloat16)
    torch.testing.assert_close(streamed(x), resident(x), rtol=0.0, atol=0.0)
    # choose_host_rows(auto) skips CPU linear probe for 8-bit weights without crashing.
    model.layers[0].mlp = streamed
    assert choose_host_rows(model, _config(host_memory=replace(PLACED, mlp_host_rows=None))) == 0
