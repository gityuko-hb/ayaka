"""Inkling 2 Loop on a CUDA GPU: eager steps, captured decode graphs and paged experts.

Everything but the last test runs in fp32 and must pick the tokens the model picks on the CPU. The
weights are random, so bf16 rounding grows over the 16 layer runs until two correct ways to compute
a step disagree; in bf16 only runs of the same kernels are compared.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.cache import CacheConfig  # noqa: E402
from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.engine import EngineConfig  # noqa: E402
from ayaka.configs.host_memory import HostMemoryConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.configs.scheduler import SchedulerConfig  # noqa: E402
from ayaka.configs.speculative import SpeculativeConfig  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.engine.llm import LLM  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from inkling_support import KnownDrafts, add_draft, alone, prompt, write_text_checkpoint  # noqa: E402
from tiny_model import tiny_tokenizer  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.gpu

NEW_TOKENS = 12
PROMPTS = tuple(tuple(32 + token for token in prompt(n, vocab=95, seed=n)) for n in (1, 8, 9, 50))


@pytest.fixture(autouse=True)
def _profiles_in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_text_checkpoint(tmp_path_factory.mktemp("inkling-gpu"))


@pytest.fixture(scope="module")
def expected(directory: Path) -> list[list[int]]:
    model = load_model(
        ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=DType.FP32)
    )
    return [alone(model, tokens, NEW_TOKENS) for tokens in PROMPTS]


def _tokens(config: EngineConfig, *, graphs: bool = False) -> list[list[int]]:
    params = SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True)
    with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
        startup = llm.engine.startup
        assert startup is not None
        assert bool(startup.graphs) == graphs
        outputs = llm.generate(list(PROMPTS), params)
        assert isinstance(outputs, list)
        llm.engine.kv.check_integrity()
        return [list(output.outputs[0].token_ids) for output in outputs]


def _config(directory: Path, dtype: DType = DType.FP32, **device: Any) -> EngineConfig:
    return EngineConfig(
        source=ModelSourceConfig(str(directory)),
        device=DeviceConfig(device="cuda", dtype=dtype, backends=("torch",), **device),
        cache=CacheConfig(block_size=4, num_blocks=200, kv_reserve_tokens=128),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=16),
    )


def test_eager_steps_by_default(directory: Path, expected: list[list[int]]) -> None:
    assert _tokens(_config(directory)) == expected


def test_captured_decode_steps(directory: Path, expected: list[list[int]]) -> None:
    assert _tokens(_config(directory, cuda_graph=True), graphs=True) == expected


@pytest.mark.parametrize("slots", [1, 12, 48])
def test_paged_experts(directory: Path, expected: list[list[int]], slots: int) -> None:
    paged = replace(_config(directory), host_memory=HostMemoryConfig(paged_expert_slots=slots))
    assert _tokens(paged) == expected


def test_paged_experts_in_bf16(directory: Path) -> None:
    config = _config(directory, DType.BF16)
    paged = replace(config, host_memory=HostMemoryConfig(paged_expert_slots=12))
    assert _tokens(paged) == _tokens(config)


def test_paged_and_placed_experts_share_one_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In bf16 with rows wide enough for the slot kernels, whatever the number of slots.

    The kernels are those of resident experts, so the tokens are the same if they are grouped too.
    """
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not cuda_kernels.inkling_slots_fit(torch.zeros(1, 128, dtype=torch.bfloat16).cuda(), 128):
        pytest.skip("the native library predates the slot kernels")
    directory = write_text_checkpoint(tmp_path / "wide", hidden_size=128, intermediate_size=128)
    config = _config(directory, DType.BF16)
    config = replace(config, device=replace(config.device, backends=("cuda", "torch")))
    batches: list[int] = []
    launch = cuda_kernels.inkling_moe_slots

    def spy(*args: Any, **kwargs: Any) -> Any:
        batches.append(len(args[3]))
        return launch(*args, **kwargs)

    monkeypatch.setattr(cuda_kernels, "inkling_moe_slots", spy)
    monkeypatch.setattr(cuda_kernels, "_inkling_grouped_fits", lambda *_: True)
    resident = _tokens(config)
    assert not batches
    for host, most in (
        (HostMemoryConfig(paged_expert_slots=1), 6),
        (HostMemoryConfig(paged_expert_slots=12), 6),
        (HostMemoryConfig(paged_expert_slots=200), 1),
        (HostMemoryConfig(weight_placement="auto"), 6),
    ):
        batches.clear()
        assert _tokens(replace(config, host_memory=host)) == resident
        assert batches
        assert max(batches) <= most
        assert host.paged_expert_slots != 1 or max(batches) > 1


def test_native_cuda_backend_eager_and_graphed(directory: Path, expected: list[list[int]]) -> None:
    from ayaka.ops.backends.cuda import kernels as cuda_kernels

    if not cuda_kernels.is_available() or not cuda_kernels.has_inkling_moe():
        pytest.skip("native CUDA Inkling 2 kernels not built")
    eager_cfg = EngineConfig(
        source=ModelSourceConfig(str(directory)),
        device=DeviceConfig(device="cuda", dtype=DType.FP32, backends=("cuda", "torch")),
        cache=CacheConfig(block_size=4, num_blocks=200, kv_reserve_tokens=128),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=16),
    )
    graphed_cfg = replace(
        eager_cfg,
        device=replace(eager_cfg.device, cuda_graph=True),
    )
    assert _tokens(eager_cfg) == expected
    assert _tokens(graphed_cfg, graphs=True) == expected


@pytest.mark.parametrize(
    "host",
    [HostMemoryConfig(weight_placement="auto"), HostMemoryConfig(paged_expert_slots=12)],
    ids=["placed", "paged"],
)
def test_experts_on_the_device_are_measured_as_weights(
    directory: Path, host: HostMemoryConfig
) -> None:
    """Counted as workspace, they were subtracted twice, and a second start ran out of memory."""
    config = replace(_config(directory, DType.BF16), host_memory=host)
    for _ in range(2):  # measured, then planned from the saved measurement
        with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
            startup = llm.engine.startup
            assert startup is not None
            model: Any = llm.engine.runner.model
            cache = model._moe_blocks()[0].experts.cache
            assert cache is not None
            parameters = sum(p.nbytes for p in model.parameters() if p.is_cuda)
            vision = model.vision_weight_bytes() if model.vision_loaded() else 0
            assert startup.profile.weights_bytes == parameters + vision + cache.nbytes


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graphs"])
@pytest.mark.parametrize("backends", [("torch",), ("cuda", "torch")], ids="+".join)
def test_draft_windows(
    directory: Path,
    expected: list[list[int]],
    monkeypatch: pytest.MonkeyPatch,
    backends: tuple[str, ...],
    graphs: bool,
) -> None:
    drafts = KnownDrafts([[*p, *out] for p, out in zip(PROMPTS, expected, strict=True)])
    monkeypatch.setattr("ayaka.engine.speculation.LookupProposer", lambda **_: drafts)
    config = replace(
        _config(directory),
        device=DeviceConfig(device="cuda", dtype=DType.FP32, backends=backends, cuda_graph=graphs),
        speculative=SpeculativeConfig(
            enabled=True, method="lookup", max_draft_tokens=4, controller="fixed", fixed_k=4
        ),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=64),
    )
    assert _tokens(config, graphs=graphs) == expected
    assert {1, 2, 5} <= set(drafts.commits)


def test_drafts_are_turned_off_over_sealkv(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    directory = write_text_checkpoint(tmp_path / "wide", head_dim=64, swa_head_dim=64)
    config = _config(directory, DType.BF16)
    config = replace(
        config,
        cache=replace(config.cache, block_size=16, kv_dtype="sealkv_k4v2"),
        speculative=SpeculativeConfig(enabled=True, method="lookup"),
    )
    with (
        caplog.at_level(logging.WARNING),
        LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm,
    ):
        assert llm.engine.runner.proposer is None
    assert "speculative lookup disabled: the model has recurrent-state layers" in caplog.text


@pytest.mark.parametrize("graphs", [False, True], ids=["eager", "graphs"])
def test_the_bundled_draft_changes_no_token(
    tmp_path: Path, expected: list[list[int]], graphs: bool
) -> None:
    directory = write_text_checkpoint(tmp_path / "with-draft")
    add_draft(directory)
    config = replace(
        _config(directory),
        device=DeviceConfig(
            device="cuda", dtype=DType.FP32, backends=("cuda", "torch"), cuda_graph=graphs
        ),
        speculative=SpeculativeConfig(
            enabled=True, method="dspark", max_draft_tokens=4, controller="fixed", fixed_k=4
        ),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=64),
    )
    with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
        outputs = llm.generate(
            list(PROMPTS), SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True)
        )
        assert isinstance(outputs, list)
        assert [list(output.outputs[0].token_ids) for output in outputs] == expected
        proposer = llm.engine.runner.proposer  # ``None`` once a drafter has failed
        assert proposer is not None
        assert proposer.name == "dspark"
