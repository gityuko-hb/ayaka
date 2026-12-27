"""Graphs of a model whose experts are paged: cut at every routing, exact on every miss."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.cache import CacheConfig  # noqa: E402
from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.engine import EngineConfig  # noqa: E402
from ayaka.configs.host_memory import HostMemoryConfig  # noqa: E402
from ayaka.configs.model import ModelConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.configs.scheduler import SchedulerConfig  # noqa: E402
from ayaka.configs.speculative import SpeculativeConfig  # noqa: E402
from ayaka.core.params import SamplingParams  # noqa: E402
from ayaka.core.request import GenerateRequest  # noqa: E402
from ayaka.core.types import RequestId  # noqa: E402
from ayaka.engine.build import build_engine, plan_engine  # noqa: E402
from ayaka.engine.weight_placement import place_weights  # noqa: E402
from ayaka.layers.embedding.token import TokenEmbedding  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock, paged_experts, paged_graph_rows  # noqa: E402
from ayaka.memory import _native_paged_pool as native_pool  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.memory.placement import WeightAccess  # noqa: E402
from ayaka.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.torch.linear_attention import verify_graph_safe  # noqa: E402
from ayaka.speculative.proposer import Proposal  # noqa: E402
from ayaka.speculative.suffix import SuffixAutomatonProposer  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.utils.split_graph import SplitGraph  # noqa: E402
from ayaka.weights.quant import read_quant_format  # noqa: E402
from tiny_model import tiny_tokenizer  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

    from ayaka.memory.placement import WeightPlacement

_EXPERTS = 8
_TOP_K = 2


def _write_checkpoint(directory: Path, *, fp8: bool) -> None:
    """A random Qwen3.5 mixture-of-experts checkpoint, with block FP8 weights or none."""
    safetensors: Any = pytest.importorskip("safetensors.torch")
    raw: dict[str, Any] = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "tie_word_embeddings": False,
        "text_config": {
            "vocab_size": 260,
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "attn_output_gate": True,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "num_experts": _EXPERTS,
            "num_experts_per_tok": _TOP_K,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        },
    }
    if fp8:
        gates = [f"model.language_model.layers.{i}.mlp.gate" for i in range(4)]
        raw["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head", *gates],
        }
    model = Qwen3_5MoeForConditionalGeneration(
        ModelConfig.from_hf_config(raw),
        ops=load_backend(["torch"], device="cpu", dtype=DType.FP32),
        dtype=DType.FP32,
        quant=read_quant_format(raw) if fp8 else None,
        device="meta",
    )
    generator = torch.Generator().manual_seed(11)
    state: dict[str, Any] = {}
    for spec in model.checkpoint_specs():
        name = spec.name.replace("weight_scale", "weight_scale_inv")
        value = torch.randn(spec.shape, generator=generator)
        if spec.dtype is DType.FP8_E4M3:
            value = value.to(torch.float8_e4m3fn)
        elif name.endswith("scale_inv"):
            value = value.abs() * 0.2
        else:
            value = value * 0.2
        state[name] = value
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    safetensors.save_file(state, str(directory / "model.safetensors"))


def _request(name: str, prompt_seed: int, max_tokens: int, **sampling: Any) -> GenerateRequest:
    generator = torch.Generator().manual_seed(prompt_seed)
    prompt = tuple(int(t) for t in torch.randint(32, 127, (5 + prompt_seed,), generator=generator))
    options = {"temperature": 0.0, **sampling}
    return GenerateRequest(
        request_id=RequestId(name),
        prompt=prompt,
        sampling=SamplingParams(max_tokens=max_tokens, ignore_eos=True, **options),
    )


def _generate(
    checkpoint: Path,
    *,
    graphs: bool,
    slots: int,
    earlier: int = 0,
    lookahead: int = 0,
    drafts: int = 0,
    host_threads: int = 0,
    pageable: bool = False,
    pruned_head: bool = False,
) -> tuple[dict[str, list[int]], int]:
    """The tokens of three requests that end at different steps, and the graph replays.

    With ``drafts``, the replays of verify windows of up to that many draft tokens per request.
    ``pageable`` experts are not page-locked, so the native replay cannot take them.
    """
    engine = build_engine(
        EngineConfig(
            source=ModelSourceConfig(str(checkpoint), offline=True),
            device=DeviceConfig(
                device="cuda",
                dtype=DType.BF16,
                backends=("torch",),
                cuda_graph=graphs,
                graph_buckets=(1, 2, 4, 8),
                pruned_head=pruned_head,
            ),
            cache=CacheConfig(block_size=16, num_blocks=65, prefix_cache=False),
            scheduler=SchedulerConfig(max_running=8, max_tokens_per_step=64),
            host_memory=HostMemoryConfig(
                paged_expert_slots=slots,
                paged_expert_lookahead=lookahead,
                paged_expert_host_threads=host_threads,
                expert_pin_mode="staging" if pageable else "all",
                expert_host_compute_max_rows=0,
            ),
            speculative=SpeculativeConfig(
                enabled=drafts > 0,
                method="suffix",
                controller="fixed",
                max_draft_tokens=max(1, drafts),
                fixed_k=drafts,
            ),
        ),
        tokenizer=tiny_tokenizer(),
    )

    def run(requests: list[GenerateRequest]) -> dict[str, list[int]]:
        for request in requests:
            engine.add_request(request)
        tokens: dict[str, list[int]] = {}
        while engine.has_unfinished:
            for output in engine.step():
                assert output.error is None
                if output.finished:
                    tokens[str(output.request_id)] = list(output.outputs[0].token_ids)
        return tokens

    try:
        pool = paged_experts(engine.runner.model)
        assert pool is not None
        assert (engine.runner.model.pruned_head is not None) == pruned_head
        graph = engine.runner.graph
        assert (graph is not None) == graphs
        if graph is not None:
            # The experts of all the rows of a layer have to fit the pool together.
            assert graph.buckets == tuple(b for b in (1, 2, 4, 8) if b * _TOP_K <= slots)
        for seed in range(earlier):  # leaves other experts in the pool
            run([_request(f"earlier-{seed}", 5 + seed, 6)])
        before, replays = pool.stats(), graph.replays if graph is not None else 0
        native = pool.replay_stats()
        tokens = run(
            [
                _request("a", 1, 14),
                _request("b", 2, 9),
                _request("s", 3, 12, temperature=0.8, seed=7),
            ]
        )
        after = pool.stats()
        if slots < 4 * _EXPERTS:
            assert after.misses > before.misses
            assert after.evictions > before.evictions
        replays = graph.replays - replays if graph is not None else 0
        windows = graph.verify_replays if graph is not None else 0
        done = pool.replay_stats()
        # One native call per replayed step with the library, and prefetches only on request.
        library = pool.native_replays and not pageable
        assert done.runs - native.runs == (replays + windows if library else 0)
        assert (done.host_experts > 0) == (host_threads > 0 and library)
        assert (done.prefetched > native.prefetched) == (
            lookahead > 0 and library and slots < 4 * _EXPERTS
        )
        assert done.used + done.wasted <= done.prefetched
        return tokens, windows if drafts else replays
    finally:
        engine.shutdown()


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_the_pruned_head_draws_the_tokens_of_the_dense_head(tmp_path: Path) -> None:
    """Requests end at different steps, so the last ones decode alone, greedy and sampled."""
    pytest.importorskip("triton")
    _write_checkpoint(tmp_path, fp8=True)
    dense, replays = _generate(tmp_path, graphs=True, slots=4 * _EXPERTS)
    assert _generate(tmp_path, graphs=True, slots=4 * _EXPERTS, pruned_head=True) == (
        dense,
        replays,
    )


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("fp8", [False, True])
def test_split_graphs_draw_the_tokens_of_eager_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fp8: bool
) -> None:
    """With room for a quarter of the experts, for all of them, and after other requests.

    An eager step picks its kernel by how the routes fall on resident and missing experts, so its
    rounding depends on what the pool holds. Here every eager step uses the kernel of the graphs.
    """
    pytest.importorskip("triton")
    monkeypatch.setattr("ayaka.memory.expert_pool._INDEXED_MAX_ROUTES_PER_EXPERT", float("inf"))
    _write_checkpoint(tmp_path, fp8=fp8)
    eager, _ = _generate(tmp_path, graphs=False, slots=_EXPERTS)
    assert {name: len(ids) for name, ids in eager.items()} == {"a": 14, "b": 9, "s": 12}
    for slots, earlier in ((_EXPERTS, 0), (_EXPERTS, 2), (4 * _EXPERTS, 0)):
        tokens, replays = _generate(tmp_path, graphs=True, slots=slots, earlier=earlier)
        assert tokens == eager
        assert replays == 13  # every decode step of the longest request


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_placed_fp8_experts_run_missing_on_host_in_native_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Placed FP8 experts owned by RAM run on CPU host threads inside native C++ PagedReplay."""
    pytest.importorskip("triton")
    if not native_pool.replay_available():
        pytest.skip("ayaka_cuda_kernels not built")
    _write_checkpoint(tmp_path, fp8=True)

    def small_device(config: EngineConfig, units: Any, **_: int) -> WeightPlacement:
        experts = [unit for unit in units if unit.access is WeightAccess.ROUTED]
        always = sum(unit.nbytes for unit in units if unit.access is WeightAccess.ALWAYS)
        size = experts[0].slab_bytes
        device = always + (17 + 6) * size + 4 * len(experts)
        return place_weights(config, units, device_bytes=device, host_bytes=1 << 40)

    monkeypatch.setattr("ayaka.engine.build.place_weights", small_device)

    def generate(*, host_threads: int) -> tuple[dict[str, list[int]], int, int]:
        engine = build_engine(
            EngineConfig(
                source=ModelSourceConfig(str(tmp_path), offline=True),
                device=DeviceConfig(
                    device="cuda", dtype=DType.BF16, backends=("torch",), cuda_graph=True
                ),
                cache=CacheConfig(block_size=16, prefix_cache=False),
                scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=64),
                host_memory=HostMemoryConfig(
                    weight_placement="auto",
                    weight_ram_keep_mb=0,
                    paged_expert_host_threads=host_threads,
                ),
            ),
            tokenizer=tiny_tokenizer(),
        )
        try:
            tokens: dict[str, list[int]] = {}
            for name, seed, count in (("a", 1, 14), ("b", 2, 9)):
                engine.add_request(_request(name, seed, count))
                while engine.has_unfinished:
                    for output in engine.step():
                        assert output.error is None
                        if output.finished:
                            tokens[name] = list(output.outputs[0].token_ids)
            pool = paged_experts(engine.runner.model)
            assert pool is not None
            replay = pool.replay_stats()
            graph = engine.runner.graph
            return tokens, 0 if graph is None else graph.replays, replay.host_experts
        finally:
            engine.shutdown()

    gpu_copy_tokens, copy_replays, copy_host = generate(host_threads=0)
    host_cpu_tokens, host_replays, host_experts = generate(host_threads=2)
    assert copy_replays == 13 + 8
    assert copy_host == 0
    assert host_replays == 13 + 8
    assert host_experts > 0
    assert host_cpu_tokens == gpu_copy_tokens


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_native_replay_and_prefetching_keep_the_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python between the graphs, one native call, and one that copies expected experts ahead."""
    pytest.importorskip("triton")
    if not native_pool.replay_available():
        pytest.skip("ayaka_cuda_kernels not built")
    _write_checkpoint(tmp_path, fp8=True)
    with monkeypatch.context() as patch:
        patch.setattr(native_pool, "replay_available", lambda: False)
        expected, replays = _generate(tmp_path, graphs=True, slots=_EXPERTS)
    assert replays == 13
    for slots, lookahead in ((_EXPERTS, 0), (_EXPERTS, 1), (_EXPERTS + 3, 3)):
        tokens, replays = _generate(tmp_path, graphs=True, slots=slots, lookahead=lookahead)
        assert tokens == expected
        assert replays == 13


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_pageable_experts_keep_the_tokens_and_say_which_options_are_off(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    pytest.importorskip("triton")
    _write_checkpoint(tmp_path, fp8=True)
    expected, _ = _generate(tmp_path, graphs=True, slots=_EXPERTS)
    assert "need page-locked experts" not in caplog.text
    tokens, replays = _generate(
        tmp_path, graphs=True, slots=_EXPERTS, lookahead=1, host_threads=2, pageable=True
    )
    assert (tokens, replays) == (expected, 13)
    assert "need page-locked experts" in caplog.text


class _Oracle(SuffixAutomatonProposer):
    """Drafts the known answer, but every third draft token is wrong."""

    answers: ClassVar[dict[str, list[int]]] = {}

    def __init__(self, **_: Any) -> None:
        super().__init__()
        self._done: dict[RequestId, int] = {}

    def on_commit(self, request_id: RequestId, tokens: Any) -> None:
        self._done[request_id] = self._done.get(request_id, 0) + len(tokens)

    def propose(self, request_id: RequestId, max_k: int) -> Proposal:
        done = self._done.get(request_id, 0)
        answer = self.answers[str(request_id)][done : done + max_k]
        wrong = [t if (done + i) % 3 else (t + 1) % 256 for i, t in enumerate(answer)]
        return Proposal(tokens=tuple(wrong), confidence=8, source="oracle")


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_captured_verify_windows_keep_the_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows with accepted and refused drafts, over recurrent state and paged experts."""
    pytest.importorskip("triton")
    if not (native_pool.replay_available() and verify_graph_safe()):
        pytest.skip("ayaka_cuda_kernels not built")
    _write_checkpoint(tmp_path, fp8=True)
    room = 4 * _EXPERTS
    expected, _ = _generate(tmp_path, graphs=True, slots=room)
    monkeypatch.setattr(_Oracle, "answers", expected)
    monkeypatch.setattr("ayaka.engine.speculation.SuffixAutomatonProposer", _Oracle)
    eager, windows = _generate(tmp_path, graphs=False, slots=room, drafts=3)
    assert (eager, windows) == (expected, 0)
    for slots, host_threads in ((room, 0), (room - 8, 0), (room - 8, 2)):
        tokens, windows = _generate(
            tmp_path, graphs=True, slots=slots, drafts=3, host_threads=host_threads
        )
        assert tokens == expected
        assert 0 < windows < 13  # fewer steps than tokens


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("in_file", [False, True])
def test_split_graphs_read_placed_experts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, in_file: bool
) -> None:
    """The device owns 6 of 32 experts; the others are in RAM, or some of them in the file."""
    pytest.importorskip("triton")
    _write_checkpoint(tmp_path, fp8=False)
    planned: list[WeightPlacement] = []

    def small_device(config: EngineConfig, units: Any, **_: int) -> WeightPlacement:
        experts = [unit for unit in units if unit.access is WeightAccess.ROUTED]
        always = sum(unit.nbytes for unit in units if unit.access is WeightAccess.ALWAYS)
        table = sum(unit.nbytes for unit in units if unit.access is WeightAccess.ROWS)
        size = experts[0].slab_bytes
        # Sixteen slots for copies and the zero slot come before the six the device owns.
        device = always + (17 + 6) * size + 4 * len(experts)
        host = 32 * size + table + 10 * size if in_file else 1 << 40
        placement = place_weights(config, units, device_bytes=device, host_bytes=host)
        planned.append(placement)
        return placement

    monkeypatch.setattr("ayaka.engine.build.place_weights", small_device)

    def generate(*, graphs: bool) -> tuple[dict[str, list[int]], int]:
        engine = build_engine(
            EngineConfig(
                source=ModelSourceConfig(str(tmp_path), offline=True),
                device=DeviceConfig(
                    device="cuda", dtype=DType.BF16, backends=("torch",), cuda_graph=graphs
                ),
                cache=CacheConfig(block_size=16, prefix_cache=False),
                scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=64),
                host_memory=HostMemoryConfig(
                    weight_placement="auto", weight_file_tier=in_file, weight_ram_keep_mb=0
                ),
            ),
            tokenizer=tiny_tokenizer(),
        )
        try:
            tokens: dict[str, list[int]] = {}
            for name, seed, count in (("a", 1, 14), ("b", 2, 9)):
                engine.add_request(_request(name, seed, count))
                while engine.has_unfinished:
                    for output in engine.step():
                        assert output.error is None
                        if output.finished:
                            tokens[name] = list(output.outputs[0].token_ids)
            pool = paged_experts(engine.runner.model)
            assert pool is not None
            stats = pool.stats()
            assert stats.owned_slots == 6
            assert min(stats.owned_hits, stats.misses, stats.evictions) > 0
            graph = engine.runner.graph
            return tokens, 0 if graph is None else graph.replays
        finally:
            engine.shutdown()

    eager, _ = generate(graphs=False)
    replayed, replays = generate(graphs=True)
    assert replayed == eager
    assert replays == 13 + 8  # every decode step of both requests
    assert all(bool(placement.file_bytes) == in_file for placement in planned)


def _paged_block(slots: int, *, host_rows: int = 0) -> MoEBlock:
    pool = PagedExpertPool(
        slots, 1, 4, 32, 16, dtype=torch.float32, device="cpu", host_compute_max_rows=host_rows
    )
    return MoEBlock(
        32,
        16,
        4,
        2,
        renormalize=True,
        ops=load_backend(["torch"], device="cpu", dtype=DType.FP32),
        dtype=torch.float32,
        expert_pool=pool,
    )


@pytest.mark.unit
def test_the_pool_limits_the_rows_of_a_captured_step() -> None:
    assert paged_graph_rows(torch.nn.Linear(2, 2)) is None
    assert paged_graph_rows(_paged_block(5)) == 2
    # A cold expert that runs on the CPU cannot be part of a graph.
    assert paged_graph_rows(_paged_block(5, host_rows=1)) == 0


@pytest.mark.unit
def test_staging_gives_every_route_the_slot_that_holds_its_expert() -> None:
    block = _paged_block(2)
    pool = paged_experts(block)
    assert pool is not None
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.normal_()
    gate_up, down = block.experts.stacked()
    for routed in ([0, 1, 1, 0], [1, 2], [3, 0], [3, 3]):
        slots = pool._assign_slots(0, routed, gate_up, down, None)
        for expert, slot in zip(routed, slots, strict=True):
            torch.testing.assert_close(pool.gate_up[slot], gate_up[expert], atol=0, rtol=0)
            torch.testing.assert_close(pool.down[slot], down[expert], atol=0, rtol=0)
    assert (pool.hits, pool.misses, pool.evictions) == (2, 5, 3)
    with pytest.raises(RuntimeError, match="insufficient"):
        pool._assign_slots(0, [0, 1, 2], gate_up, down, None)


@pytest.mark.unit
def test_pack_host_slab_roundtrips_expert_views_on_cpu() -> None:
    torch.manual_seed(19)
    pool = PagedExpertPool(4, 1, 6, 32, 16, dtype=torch.bfloat16, device="cpu")
    gu = torch.randn((6, 32, 32), dtype=torch.bfloat16)
    dn = torch.randn((6, 32, 16), dtype=torch.bfloat16)
    slab, (gu_v, dn_v), scales = pool.pack_host_slab(gu, dn)
    assert scales is None
    assert slab.shape == (6, pool.slab_bytes)
    torch.testing.assert_close(gu_v, gu, atol=0, rtol=0)
    torch.testing.assert_close(dn_v, dn, atol=0, rtol=0)


def _controller_stats(pool: PagedExpertPool) -> Any:
    """What the slot controller decided; how the bytes travel (slab or staging ring) may differ."""
    return replace(pool.stats(), staged_copies=0)


@pytest.mark.gpu
def test_paged_slab_cpp_controller_matches_python_fallback() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(17)
    num_layers, num_experts, hidden, inner, cap = 2, 6, 32, 16, 4
    gu_hosts = [
        torch.randn((num_experts, 2 * inner, hidden), dtype=torch.bfloat16)
        for _ in range(num_layers)
    ]
    dn_hosts = [
        torch.randn((num_experts, hidden, inner), dtype=torch.bfloat16) for _ in range(num_layers)
    ]
    ops = load_backend(["torch"], device="cuda", dtype=DType.BF16, cuda_graph=True)

    py_pool = PagedExpertPool(
        cap, num_layers, num_experts, hidden, inner, dtype=torch.bfloat16, device="cuda"
    )
    cpp_pool = PagedExpertPool(
        cap, num_layers, num_experts, hidden, inner, dtype=torch.bfloat16, device="cuda"
    )
    slabs = [cpp_pool.pack_host_slab(g, d) for g, d in zip(gu_hosts, dn_hosts, strict=True)]
    assert slabs[0][0].is_pinned()
    assert slabs[0][1][0].is_pinned()

    py_pool.stage_experts(0, [0, 2], gu_hosts[0], dn_hosts[0])
    cpp_pool.stage_experts(0, [0, 2], slabs[0][1][0], slabs[0][1][1], host_slab=slabs[0][0])

    steps = SplitGraph(None)
    route_seq = [
        (0, torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda")),
        (1, torch.tensor([[1, 4], [5, 0]], dtype=torch.int32, device="cuda")),
        (0, torch.tensor([[2, 5], [1, 3]], dtype=torch.int32, device="cuda")),
    ]
    x = torch.randn((2, hidden), dtype=torch.bfloat16, device="cuda")
    weights = torch.full((2, 2), 0.5, dtype=torch.bfloat16, device="cuda")

    py_outs: list[Any] = []
    cpp_outs: list[Any] = []
    for layer_idx, ids in route_seq:
        py_pool.graph_rows = 2
        cpp_pool.graph_rows = 2
        py_outs.append(
            py_pool.dispatch_split(
                layer_idx,
                x,
                gu_hosts[layer_idx],
                dn_hosts[layer_idx],
                weights,
                ids,
                ops.moe.expert_rows,
                split=steps.split,
            )
        )
        cpp_outs.append(
            cpp_pool.dispatch_split(
                layer_idx,
                x,
                slabs[layer_idx][1][0],
                slabs[layer_idx][1][1],
                weights,
                ids,
                ops.moe.expert_rows,
                split=steps.split,
                host_slab=slabs[layer_idx][0],
            )
        )
        assert cpp_pool.hits == py_pool.hits
        assert cpp_pool.misses == py_pool.misses
        assert cpp_pool.evictions == py_pool.evictions
        assert _controller_stats(cpp_pool) == _controller_stats(py_pool)

    for y_cpp, y_py in zip(cpp_outs, py_outs, strict=True):
        torch.testing.assert_close(y_cpp, y_py, atol=0, rtol=0)

    torch.testing.assert_close(
        cpp_pool.dispatch_exact(
            0,
            x,
            slabs[0][1][0],
            slabs[0][1][1],
            weights,
            route_seq[0][1],
            ops.moe.expert_rows,
            host_slab=slabs[0][0],
        ),
        py_pool.dispatch_exact(
            0,
            x,
            gu_hosts[0],
            dn_hosts[0],
            weights,
            route_seq[0][1],
            ops.moe.expert_rows,
        ),
        atol=0,
        rtol=0,
    )
    assert _controller_stats(cpp_pool) == _controller_stats(py_pool)
    for l_idx in range(num_layers):
        for eid in range(num_experts):
            assert cpp_pool.slot_of(l_idx, eid) == py_pool.slot_of(l_idx, eid)


@pytest.mark.unit
def test_host_embed_offload_reduces_planned_device_weights(tmp_path: Path) -> None:
    from ayaka.engine._plan_helpers import device_weights_bytes, should_offload_embed_to_host

    _write_checkpoint(tmp_path, fp8=False)
    raw = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    cfg_model = ModelConfig.from_hf_config(raw)
    ops = load_backend(["torch"], device="cpu", dtype=DType.BF16)
    model = Qwen3_5MoeForConditionalGeneration(cfg_model, ops=ops, dtype=DType.BF16, device="meta")

    def _ecfg(offload_embed: bool | None) -> EngineConfig:
        return EngineConfig(
            source=ModelSourceConfig(str(tmp_path), offline=True),
            device=DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",)),
            host_memory=HostMemoryConfig(
                paged_expert_slots=_EXPERTS, offload_embed_to_host=offload_embed
            ),
        )

    assert should_offload_embed_to_host(model, _ecfg(None)) is True
    assert should_offload_embed_to_host(model, _ecfg(True)) is True
    assert should_offload_embed_to_host(model, _ecfg(False)) is False
    embed_bytes = model.embed_tokens.weight.numel() * model.embed_tokens.weight.element_size()
    assert (
        device_weights_bytes(model, _ecfg(False)) - device_weights_bytes(model, _ecfg(None))
        == embed_bytes
    )


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_host_embed_offload_matches_gpu_embed_in_paged_graphs(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    _write_checkpoint(tmp_path, fp8=True)

    def _cfg(offload_embed: bool | None) -> EngineConfig:
        return EngineConfig(
            source=ModelSourceConfig(str(tmp_path), offline=True),
            device=DeviceConfig(
                device="cuda", dtype=DType.BF16, backends=("torch",), cuda_graph=True
            ),
            cache=CacheConfig(block_size=16, num_blocks=32, prefix_cache=False),
            scheduler=SchedulerConfig(max_running=4, max_tokens_per_step=64),
            host_memory=HostMemoryConfig(
                paged_expert_slots=_EXPERTS,
                expert_host_compute_max_rows=0,
                offload_embed_to_host=offload_embed,
            ),
        )

    plan_auto = plan_engine(_cfg(None))
    plan_gpu = plan_engine(_cfg(False))
    assert plan_auto.weights_bytes < plan_gpu.weights_bytes

    def _run_tokens(offload_embed: bool | None) -> list[int]:
        eng = build_engine(_cfg(offload_embed), tokenizer=tiny_tokenizer())
        try:
            embed = eng.runner.model.embed_tokens
            assert isinstance(embed, TokenEmbedding)
            if offload_embed is False:
                assert embed.host_resident is False
                assert embed.weight.device.type == "cuda"
            else:
                assert embed.host_resident is True
                assert embed.weight.device.type == "cpu"
            eng.add_request(_request("h", 1, 10))
            while eng.has_unfinished:
                for out in eng.step():
                    assert out.error is None
                    if out.finished:
                        return list(out.outputs[0].token_ids)
            raise AssertionError("request did not finish")
        finally:
            eng.shutdown()

    assert _run_tokens(None) == _run_tokens(False)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
@pytest.mark.parametrize("host_threads", [0, 2])
def test_monolithic_paged_graph_captures_one_graph_and_zero_stalls_on_hit(
    tmp_path: Path, host_threads: int
) -> None:
    """Monolithic replay captures 1 CUDA graph (not N+1 splits) and has 0 misses once warm."""
    pytest.importorskip("triton")
    if not native_pool.mono_replay_available():
        pytest.skip("ayaka_cuda_kernels monolithic replay not built")
    _write_checkpoint(tmp_path, fp8=True)
    eager, _ = _generate(tmp_path, graphs=False, slots=4 * _EXPERTS)
    engine = build_engine(
        EngineConfig(
            source=ModelSourceConfig(str(tmp_path), offline=True),
            device=DeviceConfig(
                device="cuda", dtype=DType.BF16, backends=("torch",), cuda_graph=True
            ),
            cache=CacheConfig(block_size=16, prefix_cache=False),
            scheduler=SchedulerConfig(max_running=1, max_tokens_per_step=64),
            host_memory=HostMemoryConfig(
                paged_expert_slots=4 * _EXPERTS,
                paged_expert_host_threads=host_threads,
            ),
        ),
        tokenizer=tiny_tokenizer(),
    )
    try:
        graph_runner = engine.runner.graph
        assert graph_runner is not None
        captured = list(graph_runner._graphs.values())
        assert captured
        assert all(
            getattr(g, "num_graphs", 0) == 1 and getattr(g, "fused", False) for g in captured
        )
        pool = paged_experts(engine.runner.model)
        assert pool is not None

        def run_once(req_name: str) -> tuple[list[int], int, int]:
            engine.add_request(_request(req_name, 1, 14), stream=True)
            tokens: list[int] = []
            st0 = None
            while engine.has_unfinished:
                for out in engine.step():
                    assert out.error is None
                    if out.outputs and out.outputs[0].token_ids:
                        if st0 is None:
                            st0 = pool.stats()
                        tokens.extend(int(t) for t in out.outputs[0].token_ids)
            st1 = pool.stats()
            assert st0 is not None
            return tokens, st1.hits - st0.hits, st1.misses - st0.misses

        first_tokens, _, _ = run_once("warm")
        second_tokens, hits2, misses2 = run_once("hot")
        assert first_tokens == eager["a"]
        assert second_tokens == eager["a"]
        assert hits2 > 0
        if host_threads == 0:
            assert misses2 == 0
    finally:
        engine.shutdown()
