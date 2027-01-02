"""Exercise real scheduler transitions, live attention hooks and decode graph staging."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import torch

from ayaka.configs.device import DeviceConfig
from ayaka.configs.scheduler import SchedulerConfig
from ayaka.core.errors import ConfigError
from ayaka.core.params import SamplingParams
from ayaka.core.request import TokenizedRequest
from ayaka.core.types import ForwardMode, RequestId
from ayaka.entrypoints.cli._flags import build_parser
from ayaka.execution.piecewise_graph import PiecewiseDecoder
from ayaka.execution.runner import ModelRunner
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.sealkv import SEALKV_K4V2_CODEC, SealKVPool, SealKVSpec
from ayaka.kvcache.sealkv_manager import SealKVSessionManager
from ayaka.kvcache.storage.pool import KVPool
from ayaka.kvcache.storage.spec import KVGroup
from ayaka.layers.context import ForwardContext
from ayaka.models.llama import LlamaForCausalLM
from ayaka.ops.backend import load_backend
from ayaka.scheduler.scheduler import Scheduler
from ayaka.utils.dtypes import DType
from gpt2_support import load_hf_state
from llama_support import llama_config, llama_state


@pytest.mark.unit
def test_piecewise_graph_config_cli_and_decoder_blocks() -> None:
    with pytest.raises(ConfigError) as exc_info:
        DeviceConfig(device="cpu", piecewise_graph=True)
    assert exc_info.value.code == "GRAPH_NEEDS_CUDA"
    assert DeviceConfig(device="cuda", piecewise_graph=True).piecewise_graph is True
    args = build_parser().parse_args(["run", "m", "--piecewise-graph"])
    assert args.piecewise_graph is True
    config = llama_config(
        hidden_size=64,
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=32,
        intermediate_size=128,
        max_position_embeddings=64,
    )
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    model = LlamaForCausalLM(config, ops=ops, dtype=DType.FP32, device="cpu")
    blocks = model.decoder_blocks()
    assert len(blocks) == len(model.layers)
    assert all(b is layer for b, layer in zip(blocks, model.layers, strict=True))


@torch.inference_mode()
def _execute(codec: str, graphs: bool) -> dict[str, list[int]]:
    config = llama_config(
        hidden_size=128,
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=64,
        intermediate_size=256,
        max_position_embeddings=256,
    )
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16, cuda_graph=True)
    model = LlamaForCausalLM(config, ops=ops, dtype=DType.BF16, device="cuda")
    load_hf_state(model, llama_state(config, seed=77))
    model.eval()
    [group] = model.kv_specs(block_size=16, layout=ops.kvcache.layout())
    assert isinstance(group, KVGroup)
    kv = KVCacheManager([group], [64], max_requests=4, max_blocks_per_request=16)
    pool = KVPool(group, 64, device="cuda")
    scheduler = Scheduler(
        SchedulerConfig(max_running=4, max_tokens_per_step=32, mixed_batches=True),
        kv,
        max_model_len=256,
    )
    manager = None
    if codec:
        spec = SealKVSpec(2, 1, 64, DType.BF16, codec=codec, sink_blocks=1, window_blocks=1)
        manager = SealKVSessionManager(
            SealKVPool(spec, 64, 64, device="cuda"), model_id="piecewise"
        )
    runner = ModelRunner(
        model,
        [pool],
        kv.table,
        max_rows=64,
        device="cuda",
        piecewise_graph=graphs,
        sealkv_manager=manager,
        sealkv_layer_ids=group.layer_ids if codec else (),
    )
    if manager:
        manager.pool.buffers(0).raw_k[0].fill_(37)
    if graphs:
        runner.capture_graphs((1, 2, 4), allow_eager_fallback=False)

    def admit(name: str, n: int, count: int = 12) -> None:
        rid = RequestId(name)
        tokens = tuple((i * 11 + 7) % 64 for i in range(n))
        scheduler.add_request(
            TokenizedRequest(
                request_id=rid,
                prompt_token_ids=tokens,
                sampling=SamplingParams(temperature=0.7, seed=33, max_tokens=count),
            )
        )
        runner.admit_sealkv(rid, tokens)

    admit("a", 32)
    outputs: dict[str, list[int]] = {}
    modes = []
    mixed = False
    pointers = set()
    while (step := scheduler.schedule()) is not None:
        modes.append(step.mode)
        # Python scheduler issues mixed batches as PREFILL with a decode row first.
        mixed |= (
            len(step.rows_per_request) > 1
            and step.rows_per_request[0] == 1
            and step.rows_per_request[1] > 1
        )
        scheduler.update(runner.execute(step))
        if runner.piecewise:
            pointers.add((runner.piecewise.hidden.data_ptr(), runner.piecewise.residual.data_ptr()))
        for event in scheduler.take_events():
            outputs.setdefault(event.request_id, []).extend(event.token_ids)
            runner.commit_sealkv(event.request_id, event.token_ids)
        if len(modes) == 1:
            admit("b", 127)
    # Repeat the largest real prefill bucket on both sides of a singleton.
    for rid, size in (("large", 32), ("one", 1), ("large2", 32)):
        admit(rid, size, 1)
        step = scheduler.schedule()
        assert step is not None
        assert sum(step.rows_per_request) == size
        scheduler.update(runner.execute(step))
        for event in scheduler.take_events():
            outputs.setdefault(event.request_id, []).extend(event.token_ids)
        if runner.piecewise:
            pointers.add((runner.piecewise.hidden.data_ptr(), runner.piecewise.residual.data_ptr()))
        if manager:
            from ayaka.ops.backends.cuda import kernels

            sentinel = manager.pool.buffers(0).raw_k[0]
            if kernels.is_available():
                assert torch.all(sentinel == 37)
            else:
                # Graph-safe torch store_raw masks padded rows to 0 at reserved block 0, slot 0.
                assert torch.all((sentinel == 37) | (sentinel == 0))
                assert torch.all(sentinel[1:] == 37)
            runner.release_sealkv(RequestId(rid))
    assert outputs["large"] == outputs["large2"]
    assert mixed
    assert ForwardMode.DECODE in modes
    if graphs:
        assert len(pointers) == 1
        assert runner.piecewise is not None
        assert runner.piecewise.replays >= 7
        assert {1, 32} <= {stat.bucket for stat in runner.piecewise.runner.stats}
        assert runner.graph is not None
        assert runner.graph.replays > 0
    if manager:
        assert manager.stats().sealed_used_blocks > 0
    kv.check_integrity()
    runner.release()
    return outputs


@pytest.mark.gpu
@pytest.mark.parametrize("codec", ["", SEALKV_K4V2_CODEC])
def test_piecewise_replay(codec: str) -> None:
    eager = _execute(codec, False)
    graphed = _execute(codec, True)
    assert eager == graphed
    assert len(set(graphed["b"])) > 1


@pytest.mark.gpu
@torch.inference_mode()
def test_piecewise_decoder_guards() -> None:
    config = llama_config(
        hidden_size=128,
        num_attention_heads=2,
        num_kv_heads=1,
        head_dim=64,
        intermediate_size=256,
        max_position_embeddings=64,
    )
    ops = load_backend(("torch",), device="cuda", dtype=DType.BF16, cuda_graph=True)
    model = LlamaForCausalLM(config, ops=ops, dtype=DType.BF16, device="cuda")
    load_hf_state(model, llama_state(config, seed=79))
    model.eval()
    [group] = model.kv_specs(block_size=16, layout=ops.kvcache.layout())
    assert isinstance(group, KVGroup)
    pool = KVPool(group, 8, device="cuda")
    meta = ops.attention.plan(
        ForwardMode.PREFILL,
        torch.tensor([6], dtype=torch.int32, device="cuda"),
        torch.tensor([6], dtype=torch.int32, device="cuda"),
        torch.tensor([[1]], dtype=torch.int32, device="cuda"),
        16,
    )
    ctx = ForwardContext(
        attention=meta, kv_buffers={lid: pool.buffers(lid) for lid in group.layer_ids}
    )
    decoder = PiecewiseDecoder(model, max_rows=4, device=torch.device("cuda"))

    # Captured ahead, every size up to the limit is there, and none twice.
    assert decoder.capture_up_to(64) == 3
    captures = len(decoder.runner.stats)
    assert [stat.bucket for stat in decoder.runner.stats] == [1, 2, 4]
    assert decoder.capture_up_to(4) == 3
    assert len(decoder.runner.stats) == captures

    empty_out = decoder.forward(torch.empty(0, dtype=torch.long, device="cuda"), ctx)
    assert empty_out.shape == (0, 128)
    assert decoder.replays == 0

    ids = torch.arange(6, dtype=torch.long, device="cuda")
    expected = model(ids, ctx)
    oversized = decoder.forward(ids, ctx)
    assert decoder.replays == 0
    torch.testing.assert_close(oversized, expected, rtol=0, atol=0)
