"""Regression tests for PR 1: fast safe startup, single-pass headers, and async expert warmup."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from ayaka.configs.device import DeviceConfig
from ayaka.configs.engine import EngineConfig
from ayaka.configs.host_memory import HostMemoryConfig
from ayaka.configs.model_source import ModelSourceConfig
from ayaka.core.errors import ConfigError
from ayaka.engine.profile import ProfileKey, StartupProfile, load_profile
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.entrypoints.cli.command import _engine_config
from ayaka.memory.budget import BudgetInputs, KVCost, plan_budget
from ayaka.utils.dtypes import DType
from ayaka.weights.safetensors import SafetensorsFile

torch: Any = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from ayaka.device.context import MemoryReading  # noqa: E402
from ayaka.engine import startup as engine_startup  # noqa: E402
from ayaka.engine.memory_setup import configure_weight_offload  # noqa: E402
from ayaka.engine.startup import startup_run  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from tiny_model import tiny_engine_config, write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit

MIB = 2**20


def _sample_key() -> ProfileKey:
    return ProfileKey.build(
        device="Test GPU sm_86",
        model="fast-startup-test",
        dtype="fp16",
        providers=(("attention", "torch"), ("norm", "torch")),
        block_size=16,
    )


def _sample_profile(
    key: ProfileKey | None = None, *, activation_tokens: int = 512
) -> StartupProfile:
    return StartupProfile(
        key=key or _sample_key(),
        weights_bytes=100 * MIB,
        kv_bytes=200 * MIB,
        runtime_bytes=300 * MIB,
        activation_tokens=activation_tokens,
        activation_peak_bytes=48 * MIB,
        workspace_bytes=64 * MIB,
        released_activation_bytes=48 * MIB,
        sampling_peak_bytes=16 * MIB,
        graph_bytes=0,
        prefill_seconds=1.5,
        decode_seconds={1: 0.01},
    )


def _make_fake_startup_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    reading: MemoryReading,
    reprofile: bool = False,
) -> tuple[EngineConfig, Any, Any, Any, list[int]]:
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    measure_calls: list[int] = []

    class _FakeDevice:
        def __init__(self, spec: object) -> None:
            self.spec = spec
            self.torch_device = torch.device("cuda:0")

        def synchronize(self) -> None:
            pass

        def memory(self) -> MemoryReading:
            return reading

    import ayaka.device.context as device_context

    monkeypatch.setattr(device_context, "Device", _FakeDevice)

    def _fake_measure(*args: Any, **kwargs: Any) -> StartupProfile:
        measure_calls.append(int(kwargs["chunk_tokens"]))
        return replace(
            _sample_profile(kwargs["key"], activation_tokens=int(kwargs["chunk_tokens"])),
            weights_bytes=100 * MIB,
            kv_bytes=int(kwargs["kv_bytes"]),
            workspace_bytes=16 * MIB,
            released_activation_bytes=16 * MIB,
            sampling_peak_bytes=0,
        )

    monkeypatch.setattr(engine_startup, "measure_startup", _fake_measure)
    base_cfg = tiny_engine_config(tmp_path)
    cfg = EngineConfig(
        source=base_cfg.source,
        device=DeviceConfig(device="cuda", dtype=DType.FP16, cuda_graph=False, reprofile=reprofile),
        cache=base_cfg.cache,
        scheduler=base_cfg.scheduler,
    )
    baseline = 3000 * MIB
    plan = plan_budget(
        BudgetInputs(
            baseline_bytes=baseline,
            memory_ratio=0.9,
            weights_bytes=100 * MIB,
            kv=(KVCost(bytes_per_block=MIB, block_size=16),),
            kv_reserve_tokens=64,
        )
    )
    runner: Any = SimpleNamespace(
        model=object(),
        kv_buffers={},
        draw_for_measurement=lambda logits: None,
        extra_graph_bytes=0,
        capture_graphs=lambda *a, **kw: [],
    )
    pool: Any = SimpleNamespace(
        nbytes=200 * MIB,
        usable_blocks=16,
        group=SimpleNamespace(spec=SimpleNamespace(block_size=16)),
    )
    return cfg, runner, pool, plan, measure_calls


def test_startup_run_reuses_matching_cached_profile_without_measuring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reading = MemoryReading(
        free=2400 * MIB,
        total=4096 * MIB,
        allocated=300 * MIB,
        reserved=300 * MIB,
        peak_allocated=300 * MIB,
    )
    cfg, runner, pool, plan, measure_calls = _make_fake_startup_env(
        tmp_path, monkeypatch, reading=reading
    )
    cached = _sample_profile(activation_tokens=512)

    report = startup_run(
        cfg,
        runner,
        pool,
        key=cached.key,
        plan=plan,
        baseline=3000 * MIB,
        baseline_reserved=0,
        chunk_tokens=256,
        running=1,
        cached_profile=cached,
    )

    assert report.profile_reused is True
    assert measure_calls == []
    assert report.reconciliation.matches is True
    assert report.budget.held("reserve") == cached.sampling_peak_bytes + cached.workspace_bytes


def test_startup_run_reprofile_flag_forces_live_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reading = MemoryReading(
        free=2400 * MIB,
        total=4096 * MIB,
        allocated=300 * MIB,
        reserved=300 * MIB,
        peak_allocated=300 * MIB,
    )
    cfg, runner, pool, plan, measure_calls = _make_fake_startup_env(
        tmp_path, monkeypatch, reading=reading, reprofile=True
    )
    cached = _sample_profile(activation_tokens=512)

    report = startup_run(
        cfg,
        runner,
        pool,
        key=cached.key,
        plan=plan,
        baseline=3000 * MIB,
        baseline_reserved=0,
        chunk_tokens=256,
        running=1,
        cached_profile=cached,
    )

    assert report.profile_reused is False
    assert measure_calls == [256]
    assert load_profile(cached.key) is not None


def test_startup_run_self_heals_when_cached_profile_mismatches_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Allocator holds 900 MiB instead of expected 300 MiB -> pre-graph mismatch triggers fallback.
    reading = MemoryReading(
        free=1800 * MIB,
        total=4096 * MIB,
        allocated=900 * MIB,
        reserved=900 * MIB,
        peak_allocated=900 * MIB,
    )
    cfg, runner, pool, plan, measure_calls = _make_fake_startup_env(
        tmp_path, monkeypatch, reading=reading
    )
    cached = _sample_profile(activation_tokens=512)

    report = startup_run(
        cfg,
        runner,
        pool,
        key=cached.key,
        plan=plan,
        baseline=3000 * MIB,
        baseline_reserved=0,
        chunk_tokens=256,
        running=1,
        cached_profile=cached,
    )

    assert report.profile_reused is False
    assert measure_calls == [256]


def test_startup_run_remeasures_when_chunk_exceeds_cached_activation_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reading = MemoryReading(
        free=2400 * MIB,
        total=4096 * MIB,
        allocated=300 * MIB,
        reserved=300 * MIB,
        peak_allocated=300 * MIB,
    )
    cfg, runner, pool, plan, measure_calls = _make_fake_startup_env(
        tmp_path, monkeypatch, reading=reading
    )
    cached = _sample_profile(activation_tokens=128)

    report = startup_run(
        cfg,
        runner,
        pool,
        key=cached.key,
        plan=plan,
        baseline=3000 * MIB,
        baseline_reserved=0,
        chunk_tokens=512,
        running=1,
        cached_profile=cached,
    )

    assert report.profile_reused is False
    assert measure_calls == [512]


def test_startup_run_respects_planner_skipped_graph_and_preserves_cached_graph_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reading = MemoryReading(
        free=2400 * MIB,
        total=4096 * MIB,
        allocated=300 * MIB,
        reserved=300 * MIB,
        peak_allocated=300 * MIB,
    )
    cfg, runner, pool, _plan, measure_calls = _make_fake_startup_env(
        tmp_path, monkeypatch, reading=reading
    )
    skipped_plan = plan_budget(
        BudgetInputs(
            baseline_bytes=3000 * MIB,
            memory_ratio=0.9,
            weights_bytes=100 * MIB,
            kv=(KVCost(bytes_per_block=MIB, block_size=16),),
            kv_reserve_tokens=64,
            graph_bytes_estimate=400 * MIB,
            activation_bytes_per_token=MIB,
        )
    )
    assert any(name == "graph" for name, _ in skipped_plan.skipped)

    capture_calls: list[Any] = []
    runner.capture_graphs = lambda *a, **kw: capture_calls.append((a, kw)) or []

    # 1. Auto cuda_graph=None skips capture and does not overwrite cached graph_bytes with 0.
    cached = replace(_sample_profile(activation_tokens=512), graph_bytes=400 * MIB)
    from ayaka.engine.profile import save_profile

    save_profile(cached)
    auto_cfg = replace(cfg, device=replace(cfg.device, cuda_graph=None))
    report = startup_run(
        auto_cfg,
        runner,
        pool,
        key=cached.key,
        plan=skipped_plan,
        baseline=3000 * MIB,
        baseline_reserved=0,
        chunk_tokens=256,
        running=1,
        cached_profile=cached,
    )
    assert capture_calls == []
    assert report.graphs == ()
    assert report.profile.graph_bytes == 0
    persisted = load_profile(cached.key)
    assert persisted is not None
    assert persisted.graph_bytes == 400 * MIB

    # 2. Even on live re-measure (chunk_tokens > cached.activation_tokens), preserve graph_bytes.
    report_live = startup_run(
        auto_cfg,
        runner,
        pool,
        key=cached.key,
        plan=skipped_plan,
        baseline=3000 * MIB,
        baseline_reserved=0,
        chunk_tokens=1024,
        running=1,
        cached_profile=cached,
    )
    assert capture_calls == []
    assert measure_calls == [1024]
    assert report_live.profile.graph_bytes == 0
    persisted_live = load_profile(cached.key)
    assert persisted_live is not None
    assert persisted_live.graph_bytes == 400 * MIB

    # 3. Explicit cuda_graph=True fails fast instead of trying to capture.
    explicit_cfg = replace(cfg, device=replace(cfg.device, cuda_graph=True))
    with pytest.raises(ConfigError) as exc_info:
        startup_run(
            explicit_cfg,
            runner,
            pool,
            key=cached.key,
            plan=skipped_plan,
            baseline=3000 * MIB,
            baseline_reserved=0,
            chunk_tokens=256,
            running=1,
            cached_profile=cached,
        )
    assert exc_info.value.code == "GRAPH_INCOMPATIBLE"
    assert capture_calls == []


def test_load_model_parses_each_safetensors_header_only_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt = write_tiny_gpt2(tmp_path / "tiny_ckpt").directory
    orig_init = SafetensorsFile.__init__
    opens: list[str] = []

    def _counting_init(self: SafetensorsFile, path: Any) -> None:
        opens.append(str(path))
        orig_init(self, path)

    monkeypatch.setattr(SafetensorsFile, "__init__", _counting_init)
    load_model(ModelSourceConfig(str(ckpt), offline=True), DeviceConfig(device="cpu"))
    shard_count = len(list(ckpt.glob("*.safetensors")))
    assert len(opens) == shard_count


class _TwoLayerMoE(nn.Module):
    def __init__(self, ops: Any) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                MoEBlock(16, 32, 4, 2, renormalize=True, ops=ops, dtype=torch.float32, layer_id=i)
                for i in range(2)
            ]
        )

    def forward(self, x: Any) -> Any:
        for layer in self.layers:
            x = layer(x)
        return x


def test_configure_weight_offload_lazy_and_async_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    x = torch.randn(3, 16)

    # 1. lazy warmup stages 0 experts upfront yet matches reference forward identically.
    m_lazy = _TwoLayerMoE(ops)
    with torch.no_grad():
        for p in m_lazy.parameters():
            p.normal_(0.0, 0.1)
    y_ref = m_lazy(x).clone()
    cfg_lazy = EngineConfig(
        source=ModelSourceConfig("dummy/moe"),
        host_memory=HostMemoryConfig(paged_expert_slots=4, expert_warmup="lazy"),
    )
    h_lazy = configure_weight_offload(m_lazy, cfg_lazy, ops=ops, device="cpu")
    assert h_lazy.paged_expert_pool is not None
    assert h_lazy.paged_expert_pool.stats().occupied_slots == 0
    assert torch.allclose(m_lazy(x), y_ref, atol=1e-5, rtol=1e-5)

    # 2. async warmup never calls wait_layer synchronously during setup loop.
    m_async = _TwoLayerMoE(ops)
    wait_calls: list[int] = []
    from ayaka.memory.expert_pool import PagedExpertPool

    orig_wait = PagedExpertPool.wait_layer

    def _spy_wait(self: PagedExpertPool, layer_idx: int) -> None:
        wait_calls.append(layer_idx)
        orig_wait(self, layer_idx)

    monkeypatch.setattr(PagedExpertPool, "wait_layer", _spy_wait)
    cfg_async = EngineConfig(
        source=ModelSourceConfig("dummy/moe"),
        host_memory=HostMemoryConfig(paged_expert_slots=4, expert_warmup="async"),
    )
    h_async = configure_weight_offload(m_async, cfg_async, ops=ops, device="cpu")
    assert h_async.paged_expert_pool is not None
    assert wait_calls == []
    assert h_async.paged_expert_pool.stats().occupied_slots == 4


def test_fast_startup_cli_and_config_validation() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "dummy/model",
            "--reprofile",
            "--paged-expert-slots",
            "128",
            "--expert-pin-mode",
            "staging",
            "--expert-warmup",
            "lazy",
        ]
    )
    cfg = _engine_config(args)
    assert cfg.device.reprofile is True
    assert cfg.host_memory.expert_pin_mode == "staging"
    assert cfg.host_memory.expert_warmup == "lazy"

    with pytest.raises(ConfigError):
        HostMemoryConfig(expert_pin_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        HostMemoryConfig(expert_warmup="sync")  # type: ignore[arg-type]


def test_cached_profile_reuse_warms_prefill_kernels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached startup runs warm_prefill_kernels so the first live request avoids JIT cold TTFT."""
    reading = MemoryReading(
        free=2500 * MIB,
        total=4096 * MIB,
        allocated=200 * MIB,
        reserved=200 * MIB,
        peak_allocated=200 * MIB,
    )
    cfg, runner, pool, plan, measure_calls = _make_fake_startup_env(
        tmp_path, monkeypatch, reading=reading
    )
    runner.model = nn.Linear(4, 4)
    runner.kv_buffers = {0: SimpleNamespace(codec="raw")}
    warm_calls: list[int] = []

    def _fake_warm(*args: Any, **kwargs: Any) -> float:
        warm_calls.append(int(kwargs["chunk_tokens"]))
        return 0.05

    monkeypatch.setattr(engine_startup, "warm_prefill_kernels", _fake_warm)
    cached = _sample_profile(activation_tokens=512)
    report = startup_run(
        cfg,
        runner,
        pool,
        key=cached.key,
        plan=plan,
        baseline=3000 * MIB,
        baseline_reserved=0,
        chunk_tokens=512,
        running=1,
        cached_profile=cached,
    )
    assert report.profile_reused is True
    assert measure_calls == []
    assert warm_calls == [512]
