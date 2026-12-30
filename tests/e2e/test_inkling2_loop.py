"""Inkling 2 Loop through the whole engine: batching, shared prefixes, pressure and paged experts.

The expected tokens come from running each prompt alone, whole, straight through the model;
``tests/models/test_inkling2_loop.py`` compares that path with ``transformers``.
"""

from __future__ import annotations

from collections import Counter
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
from ayaka.core.request import GenerateRequest  # noqa: E402
from ayaka.core.types import FinishReason, RequestId  # noqa: E402
from ayaka.engine._plan_helpers import device_weights_bytes  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from ayaka.engine.llm import LLM  # noqa: E402
from ayaka.engine.startup import captures_graphs_by_default  # noqa: E402
from ayaka.entrypoints.cli.command import main  # noqa: E402
from ayaka.entrypoints.console import EXIT_OK  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.models._inkling_moe import InklingExperts  # noqa: E402
from ayaka.models.base import CausalLM  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from inkling_support import (  # noqa: E402
    KnownDrafts,
    PagedRun,
    alone,
    picture,
    prompt,
    write_text_checkpoint,
)
from tiny_model import assert_cache_released, tiny_tokenizer  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.metrics.stats import IterationStats

pytestmark = pytest.mark.unit

NEW_TOKENS = 12
#: The placeholder of :func:`write_text_checkpoint`; no text prompt holds it.
IMAGE_TOKEN = 1
#: Shorter than, equal to and several times the window of 8, and one block more or less.
PROMPTS = tuple(
    tuple(32 + token for token in prompt(n, vocab=95, seed=n)) for n in (1, 7, 8, 9, 33, 50)
)
GREEDY = SamplingParams(temperature=0.0, max_tokens=NEW_TOKENS, ignore_eos=True)


class _Counts:
    """A stat logger that sums every step."""

    def __init__(self) -> None:
        self.total: Counter[str] = Counter()

    def record(self, stats: IterationStats) -> None:
        self.total["preempted"] += stats.num_preempted

    def log(self) -> None:
        pass


@pytest.fixture(scope="module")
def directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_text_checkpoint(tmp_path_factory.mktemp("inkling"))


@pytest.fixture(scope="module")
def expected(directory: Path) -> list[list[int]]:
    model = load_model(
        ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=DType.FP32)
    )
    return [alone(model, tokens, NEW_TOKENS) for tokens in PROMPTS]


def _config(directory: Path, **changes: Any) -> EngineConfig:
    base = EngineConfig(
        source=ModelSourceConfig(str(directory)),
        device=DeviceConfig(device="cpu", dtype=DType.FP32),
        cache=CacheConfig(block_size=4, num_blocks=200, kv_reserve_tokens=128),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=16),
    )
    return replace(base, **changes)


def _tokens(llm: LLM, prompts: tuple[tuple[int, ...], ...] = PROMPTS) -> list[list[int]]:
    outputs = llm.generate(list(prompts), GREEDY)
    assert isinstance(outputs, list)
    assert all(o.outputs[0].finish_reason is FinishReason.LENGTH for o in outputs)
    return [list(o.outputs[0].token_ids) for o in outputs]


@pytest.mark.parametrize(
    ("max_running", "max_tokens_per_step"), [(4, 16), (1, 5), (6, 64)], ids=str
)
def test_batching_and_chunking_change_nothing(
    directory: Path, expected: list[list[int]], max_running: int, max_tokens_per_step: int
) -> None:
    scheduler = SchedulerConfig(max_running=max_running, max_tokens_per_step=max_tokens_per_step)
    config = _config(directory, scheduler=scheduler)
    with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
        assert _tokens(llm) == expected
        kv = llm.engine.kv
        kv.check_integrity()
        assert kv.stats().num_requests == 0


def test_a_shared_prefix_resumes_from_a_state_checkpoint(
    directory: Path, expected: list[list[int]]
) -> None:
    cache = CacheConfig(
        block_size=4, num_blocks=200, kv_reserve_tokens=128, state_checkpoint_stride=1
    )
    with LLM.from_config(_config(directory, cache=cache), tokenizer=tiny_tokenizer()) as llm:
        assert _tokens(llm) == expected
        before = llm.engine.kv.stats()
        assert _tokens(llm) == expected
        after = llm.engine.kv.stats()

        assert after.state_checkpoint_hits > before.state_checkpoint_hits
        llm.engine.kv.check_integrity()


def test_preempted_requests_resume_with_the_same_tokens(
    directory: Path, expected: list[list[int]]
) -> None:
    counts = _Counts()
    config = _config(
        directory,
        cache=CacheConfig(block_size=4, num_blocks=22, kv_reserve_tokens=64),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=16),
    )
    engine = build_engine(config, tokenizer=tiny_tokenizer(), stat_loggers=(counts,))
    with LLM(engine) as llm:
        assert _tokens(llm) == expected
        assert counts.total["preempted"] > 0
        engine.kv.check_integrity()


def test_a_cancelled_request_frees_its_state_and_leaves_the_others_alone(
    directory: Path, expected: list[list[int]]
) -> None:
    config = _config(
        directory,
        cache=CacheConfig(block_size=4, num_blocks=200, kv_reserve_tokens=128, prefix_cache=False),
    )
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        for index in (3, 4, 5):
            engine.add_request(
                GenerateRequest(
                    request_id=RequestId(f"r{index}"), prompt=PROMPTS[index], sampling=GREEDY
                )
            )
        finals: dict[str, Any] = {}
        for step in range(200):
            if step == 6:
                assert engine.abort(RequestId("r4"))
            for output in engine.step():
                if output.finished:
                    finals[str(output.request_id)] = output.outputs[0]
            if not engine.has_unfinished:
                break

        assert finals["r4"].finish_reason is FinishReason.CANCELLED
        assert list(finals["r3"].token_ids) == expected[3]
        assert list(finals["r5"].token_ids) == expected[5]
        assert_cache_released(engine)
        assert engine.kv.stats().state_slots_used == 0
    finally:
        engine.shutdown()


@pytest.mark.parametrize("slots", [1, 12, 48])
def test_paged_experts_compute_the_same_tokens(
    directory: Path, expected: list[list[int]], slots: int
) -> None:
    config = _config(directory, host_memory=HostMemoryConfig(paged_expert_slots=slots))
    with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
        assert _tokens(llm) == expected
        experts = llm.engine.runner.model.get_submodule("layers.0.mlp.experts")
        assert isinstance(experts, InklingExperts)
        cache = experts.cache
        assert cache is not None
        assert cache.stats.misses > 0
        # Every expert of every layer fits in 48 slots: each is copied once.
        assert (cache.stats.evictions == 0) == (slots == 48)


@pytest.mark.parametrize("max_tokens_per_step", [5, 64])
def test_images_beside_text(
    directory: Path, expected: list[list[int]], max_tokens_per_step: int
) -> None:
    """A picture of 12 tokens, also cut by the prefill chunks, next to requests without one."""
    images = (picture(30, 17), picture(8, 8, seed=9))
    model = load_model(
        ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=DType.FP32)
    )
    before, after = PROMPTS[1], PROMPTS[3]
    prompt_ids = (*before, IMAGE_TOKEN, *after, IMAGE_TOKEN, 40)
    features = model.encode_images(images)
    assert [len(f) for f in features] == [12, 1]
    whole = [*before, *[IMAGE_TOKEN] * 12, *after, IMAGE_TOKEN, 40]
    embeds = model.embed_input_ids(torch.tensor(whole)).clone()
    embeds[len(before) : len(before) + 12] = features[0]
    embeds[-2] = features[1]
    run = PagedRun(model)
    run.admit(0, 1)
    [hidden] = run.step([(0, whole)], embeds=embeds)
    wanted = [int(model.compute_logits(hidden[-1:]).argmax())]
    while len(wanted) < NEW_TOKENS:
        [row] = run.step([(0, wanted[-1:])], decode=True)
        wanted.append(int(model.compute_logits(row).argmax()))

    config = _config(
        directory,
        cache=CacheConfig(
            block_size=4, num_blocks=200, kv_reserve_tokens=128, state_checkpoint_stride=1
        ),
        scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=max_tokens_per_step),
    )
    engine = build_engine(config, tokenizer=tiny_tokenizer())
    try:
        for turn in range(2):  # the second time the prefix is cached, picture and all
            for name, tokens, pictures in (
                ("image", prompt_ids, images),
                ("text", PROMPTS[4], ()),
                # The same tokens with another picture must not hit the first one's prefix.
                ("other", prompt_ids, (picture(30, 17, seed=77), images[1])),
            ):
                engine.add_request(
                    GenerateRequest(
                        request_id=RequestId(f"{name}{turn}"),
                        prompt=tokens,
                        sampling=GREEDY,
                        images=pictures,
                    )
                )
            finals: dict[str, list[int]] = {}
            while engine.has_unfinished:
                for output in engine.step():
                    if output.finished:
                        finals[str(output.request_id)] = list(output.outputs[0].token_ids)
            assert finals[f"image{turn}"] == wanted
            assert finals[f"text{turn}"] == expected[4]
            assert finals[f"other{turn}"] != wanted
        assert engine.kv.stats().state_checkpoint_hits > 0
        engine.kv.check_integrity()
    finally:
        engine.shutdown()


def test_decode_graphs_wait_for_a_gpu_run(directory: Path) -> None:
    """No GPU has compared captured steps with eager ones, so only ``--cuda-graph`` captures."""
    model = load_model(
        ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=DType.FP32)
    )
    assert not captures_graphs_by_default(model)
    assert CausalLM.graph_by_default


def test_the_plan_names_both_expert_formats(
    directory: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["plan", str(directory), "--device", "cpu", "--dtype", "fp32"])

    out = capsys.readouterr().out
    assert code == EXIT_OK
    assert "(NVFP4 and MXFP8 experts, the rest fp32)" in out
    [line] = [line for line in out.splitlines() if line.startswith("quantized  ")]
    assert "NVFP4 and MXFP8 experts stay packed" in line


def test_paging_takes_the_experts_out_of_the_weight_budget(directory: Path) -> None:
    model = load_model(
        ModelSourceConfig(str(directory)), DeviceConfig(device="cpu", dtype=DType.FP32)
    )
    experts = sum(p.numel() * p.element_size() for p in model.host_weight_parameters())
    # A plan for a GPU is only arithmetic; nothing runs on one.
    whole = _config(directory, device=DeviceConfig(device="cuda", dtype=DType.BF16))
    paged = replace(whole, host_memory=HostMemoryConfig(paged_expert_slots=8))
    total = sum(p.numel() * p.element_size() for p in model.parameters())

    assert experts > model.expert_cache_bytes(8) > 0
    assert device_weights_bytes(model, whole) == total
    assert device_weights_bytes(model, paged) == total - experts + model.expert_cache_bytes(8)


@pytest.mark.parametrize("draft_tokens", [1, 4, 11])
def test_refused_drafts_leave_no_trace(
    directory: Path, expected: list[list[int]], monkeypatch: pytest.MonkeyPatch, draft_tokens: int
) -> None:
    drafts = KnownDrafts([[*p, *out] for p, out in zip(PROMPTS, expected, strict=True)])
    monkeypatch.setattr("ayaka.engine.speculation.LookupProposer", lambda **_: drafts)
    speculative = SpeculativeConfig(
        enabled=True,
        method="lookup",
        max_draft_tokens=draft_tokens,
        controller="fixed",
        fixed_k=draft_tokens,
    )
    scheduler = SchedulerConfig(max_running=4, max_tokens_per_step=64)
    config = _config(directory, speculative=speculative, scheduler=scheduler)
    with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
        assert llm.engine.runner.proposer is drafts
        assert _tokens(llm) == expected
        llm.engine.kv.check_integrity()
    # Windows refused at once, taken in part and taken whole.
    assert {1, 2, min(draft_tokens + 1, 5)} <= set(drafts.commits)


def test_lookup_drafts_change_nothing(directory: Path, expected: list[list[int]]) -> None:
    config = _config(directory, speculative=SpeculativeConfig(enabled=True, method="lookup"))
    with LLM.from_config(config, tokenizer=tiny_tokenizer()) as llm:
        assert llm.engine.runner.proposer is not None
        assert _tokens(llm) == expected
