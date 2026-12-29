"""Unit tests for atomic runtime KV pool grow, shrink compaction, and OOM rollback."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from ayaka.core.errors import CapacityError, OutOfMemoryError
from ayaka.core.params import SamplingParams
from ayaka.core.request import GenerateRequest
from ayaka.core.types import FinishReason, KVLayoutKind, RequestId
from ayaka.kvcache.host_store import HostKVStore
from ayaka.kvcache.manager import KVCacheManager
from ayaka.kvcache.prefix.hash_cache import HashPrefixCache
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.storage.pool import KVPool, LatentKVPool
from ayaka.kvcache.storage.spec import KVGroup, KVSpec, LatentKVGroup, LatentKVSpec
from ayaka.utils.dtypes import DType

torch: Any = pytest.importorskip("torch")

from ayaka.engine.async_llm import AsyncLLM  # noqa: E402
from ayaka.engine.build import build_engine  # noqa: E402
from tiny_model import (  # noqa: E402
    TinyCheckpoint,
    assert_cache_released,
    greedy_reference,
    tiny_engine_config,
    tiny_tokenizer,
    write_tiny_gpt2,
)
from tokenizer_fakes import BOS  # noqa: E402

pytestmark = pytest.mark.unit


def _group(block_size: int = 4) -> KVGroup:
    spec = KVSpec(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        block_size=block_size,
        dtype=DType.FP32,
        layout=KVLayoutKind.NHD,
    )
    return KVGroup(layer_ids=(0, 1), spec=spec)


def _root(block_size: int = 4) -> ChainRoot:
    return ChainRoot(model_id="tiny", dtype="fp32", codec="raw", block_size=block_size)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> TinyCheckpoint:
    return write_tiny_gpt2(tmp_path_factory.mktemp("kv-resize"))


def test_grow_and_shrink_compact_preserve_active_and_cached_blocks() -> None:
    group = _group(4)
    pools = [KVPool(group, 6, device="cpu")]  # 5 usable blocks
    host = HostKVStore([group], capacity_blocks=8, pinned=False, allow_pageable=True)
    kv = KVCacheManager(
        [group],
        [6],
        max_requests=4,
        max_blocks_per_request=8,
        prefix=HashPrefixCache(_root(4)),
        host_store=host,
        pools=pools,
    )
    try:
        # Allocate 3 blocks for r_active and cache 2 MRU/LRU blocks.
        cached_old = [1, 2, 3, 4, 9]
        assert kv.allocate(RequestId("old"), 5, kv.match_prefix(cached_old, None))
        b_old = kv.blocks(RequestId("old"))[0][0]
        kv.storage_pools[0]._k[:, b_old].fill_(7.0)  # type: ignore[index]
        kv.commit(RequestId("old"), 5)
        kv.cache_blocks(RequestId("old"), cached_old[:4])
        kv.free(RequestId("old"))

        assert kv.allocate(
            RequestId("active"), 8, kv.match_prefix([20, 21, 22, 23, 24, 25, 26, 27], None)
        )
        b_active = kv.blocks(RequestId("active"))[0]
        kv.storage_pools[0]._k[:, b_active[0]].fill_(11.0)  # type: ignore[index]
        kv.storage_pools[0]._k[:, b_active[1]].fill_(13.0)  # type: ignore[index]
        kv.commit(RequestId("active"), 8)

        # Grow to 10 total blocks (9 usable).
        kv.resize([10])
        assert kv.usable_counts == (9,)
        assert kv.free_blocks == 7

        # Shrink down to 4 total blocks (3 usable: 2 active + 1 cached).
        kv.resize([4])
        assert kv.usable_counts == (3,)
        new_active = kv.blocks(RequestId("active"))[0]
        assert kv.storage_pools is not None
        assert isinstance(kv.storage_pools[0], KVPool)
        assert float(kv.storage_pools[0]._k[:, new_active[0]].mean().item()) == pytest.approx(11.0)
        assert float(kv.storage_pools[0]._k[:, new_active[1]].mean().item()) == pytest.approx(13.0)
        warm = kv.match_prefix(cached_old, None)
        assert warm is not None
        assert warm.num_blocks == 1

        # Shrink to 3 total (2 usable) drops the cached block and offloads it to host RAM!
        kv.resize([3])
        assert kv.usable_counts == (2,)
        assert host.has(warm.digests[0])

        with pytest.raises(CapacityError):
            kv.resize([2])  # only 1 usable, needs 2 for "active"
        assert kv.usable_counts == (2,)
        kv.free(RequestId("active"))
        kv.check_integrity()
    finally:
        host.close()


def test_oom_during_resize_rolls_back_with_prior_cache_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = _group(4)
    pools = [KVPool(group, 6, device="cpu")]
    kv = KVCacheManager(
        [group],
        [6],
        max_requests=4,
        max_blocks_per_request=8,
        prefix=HashPrefixCache(_root(4)),
        pools=pools,
    )
    prompt = [10, 11, 12, 13, 14]
    assert kv.allocate(RequestId("r1"), 5, kv.match_prefix(prompt, None))
    b0 = kv.blocks(RequestId("r1"))[0][0]
    pools[0]._k[:, b0].fill_(42.0)
    kv.commit(RequestId("r1"), 5)
    kv.cache_blocks(RequestId("r1"), prompt[:4])

    def oom_reallocate(self: KVPool, new_num_blocks: int, remap: Any) -> KVPool:
        raise torch.OutOfMemoryError("synthetic OOM while reallocating")

    monkeypatch.setattr(KVPool, "reallocate", oom_reallocate)
    with pytest.raises(OutOfMemoryError):
        kv.resize([12])

    assert kv.usable_counts == (5,)
    assert kv.storage_pools is not None
    assert kv.storage_pools[0] is pools[0]
    assert float(pools[0]._k[:, b0].mean().item()) == pytest.approx(42.0)
    kv.free(RequestId("r1"))
    kv.check_integrity()


def test_engine_resize_kv_pool_grows_and_preserves_tokens_end_to_end(
    checkpoint: TinyCheckpoint,
) -> None:
    cfg = dataclasses.replace(
        tiny_engine_config(checkpoint.directory),
        cache=dataclasses.replace(tiny_engine_config(checkpoint.directory).cache, block_size=4),
    )
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        old_usable = engine.kv.usable_counts[0]
        new_counts = engine.resize_kv_pool(old_usable + 1 + 4)
        assert new_counts == (old_usable + 4,)

        prompt = "runtime pool resize check"
        expected = greedy_reference(checkpoint.state, checkpoint.config, [BOS, *prompt.encode()], 5)
        engine.add_request(
            GenerateRequest(
                request_id=RequestId("resized"),
                prompt=prompt,
                sampling=SamplingParams(temperature=0.0, max_tokens=5),
            )
        )
        outs = []
        tokens: list[int] = []
        while engine.has_unfinished:
            for out in engine.step():
                outs.append(out)
                if out.outputs and out.outputs[0].token_ids:
                    tokens.extend(out.outputs[0].token_ids)
        assert outs[-1].outputs[0].finish_reason is FinishReason.LENGTH
        assert tokens == expected
        engine.kv.check_integrity()
        assert_cache_released(engine)
    finally:
        engine.shutdown()


def _latent_group(block_size: int = 4) -> LatentKVGroup:
    spec = LatentKVSpec(
        num_layers=2,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        block_size=block_size,
        dtype=DType.FP32,
    )
    return LatentKVGroup(layer_ids=(0, 1), spec=spec)


def test_latent_kv_pool_reallocate_and_oom_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    group = _latent_group(4)
    pool = LatentKVPool(group, 6, device="cpu")
    kv = KVCacheManager(
        [group],
        [6],
        max_requests=4,
        max_blocks_per_request=8,
        prefix=HashPrefixCache(_root(4)),
        pools=[pool],
    )
    assert kv.allocate(
        RequestId("active"), 8, kv.match_prefix([20, 21, 22, 23, 24, 25, 26, 27], None)
    )
    b0, b1 = kv.blocks(RequestId("active"))[0]
    pool._ckv[:, b0].fill_(3.5)
    pool._kpe[:, b0].fill_(4.5)
    pool._ckv[:, b1].fill_(5.5)
    pool._kpe[:, b1].fill_(6.5)
    kv.commit(RequestId("active"), 8)

    grown = kv.resize([10])
    assert len(grown) == 1
    assert isinstance(grown[0], LatentKVPool)
    assert grown[0].num_blocks == 10
    assert kv.usable_counts == (9,)

    shrunk = kv.resize([4])
    assert len(shrunk) == 1
    assert isinstance(shrunk[0], LatentKVPool)
    assert shrunk[0].num_blocks == 4
    assert kv.usable_counts == (3,)
    nb0, nb1 = kv.blocks(RequestId("active"))[0]
    assert float(shrunk[0]._ckv[:, nb0].mean().item()) == pytest.approx(3.5)
    assert float(shrunk[0]._kpe[:, nb0].mean().item()) == pytest.approx(4.5)
    assert float(shrunk[0]._ckv[:, nb1].mean().item()) == pytest.approx(5.5)
    assert float(shrunk[0]._kpe[:, nb1].mean().item()) == pytest.approx(6.5)

    def oom_reallocate(self: LatentKVPool, new_num_blocks: int, remap: Any) -> LatentKVPool:
        raise torch.OutOfMemoryError("synthetic OOM while reallocating latent pool")

    monkeypatch.setattr(LatentKVPool, "reallocate", oom_reallocate)
    with pytest.raises(OutOfMemoryError):
        kv.resize([12])
    assert kv.usable_counts == (3,)
    assert kv.storage_pools is not None
    assert kv.storage_pools[0] is shrunk[0]
    assert float(shrunk[0]._ckv[:, nb0].mean().item()) == pytest.approx(3.5)
    kv.free(RequestId("active"))
    kv.check_integrity()


def test_engine_resize_kv_pool_deepseek_mla_grow_and_shrink(tmp_path: Any) -> None:
    import json

    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.device import DeviceConfig
    from ayaka.configs.engine import EngineConfig
    from ayaka.configs.model import ModelConfig
    from ayaka.configs.model_source import ModelSourceConfig
    from ayaka.models.deepseek_mla import DeepseekV2ForCausalLM
    from ayaka.ops.backend import load_backend

    safetensors_torch: Any = pytest.importorskip("safetensors.torch")

    raw_cfg = {
        "architectures": ["DeepseekV2ForCausalLM"],
        "vocab_size": 260,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "q_lora_rank": 12,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 8,
        "v_head_dim": 8,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "rope_theta": 10000.0,
        "rope_interleave": True,
        "n_routed_experts": 0,
        "num_experts_per_tok": 0,
        "moe_intermediate_size": 0,
        "n_shared_experts": 0,
        "first_k_dense_replace": 2,
    }
    ckpt_dir = tmp_path / "tiny-deepseek-mla"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    ops = load_backend(["torch"], device="cpu", dtype=DType.FP32)
    model = DeepseekV2ForCausalLM(ModelConfig.from_hf_config(raw_cfg), ops=ops, dtype=DType.FP32)
    torch.manual_seed(17)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0.0, 0.1)

    hf_state: dict[str, Any] = {}
    for name, param in model.named_parameters():
        tensor = param.detach().contiguous()
        if name == "lm_head.weight":
            hf_state[name] = tensor
        elif name.endswith(".mlp.gate_up_proj.weight"):
            prefix = name.removesuffix("gate_up_proj.weight")
            mid = raw_cfg["intermediate_size"]
            hf_state[f"model.{prefix}gate_proj.weight"] = tensor[:mid].contiguous()
            hf_state[f"model.{prefix}up_proj.weight"] = tensor[mid:].contiguous()
        else:
            hf_name = f"model.{name}".replace(".attn.", ".self_attn.")
            hf_state[hf_name] = tensor
    safetensors_torch.save_file(hf_state, str(ckpt_dir / "model.safetensors"))

    cfg = EngineConfig(
        source=ModelSourceConfig(str(ckpt_dir), offline=True),
        device=DeviceConfig(device="cpu", dtype=DType.FP32, backends=("torch",)),
        cache=CacheConfig(block_size=4, num_blocks=17),
    )
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    try:
        assert engine.kv.storage_pools is not None
        assert isinstance(engine.kv.storage_pools[0], LatentKVPool)
        assert engine.kv.usable_counts == (16,)

        def _generate_one(req_id: str, prompt_ids: tuple[int, ...]) -> list[int]:
            engine.add_request(
                GenerateRequest(
                    request_id=RequestId(req_id),
                    prompt=prompt_ids,
                    sampling=SamplingParams(temperature=0.0, max_tokens=4),
                )
            )
            out_tokens: list[int] = []
            while engine.has_unfinished:
                for out in engine.step():
                    if out.outputs and out.outputs[0].token_ids:
                        out_tokens.extend(out.outputs[0].token_ids)
            return out_tokens

        prompt_a = tuple(range(1, 48))
        prompt_b = tuple(range(2, 49))
        baseline_a = _generate_one("base-a", prompt_a)

        # Grow beyond the original 17 physical blocks and run two long prompts concurrently.
        assert engine.resize_kv_pool(33) == (32,)
        assert isinstance(engine.kv.storage_pools[0], LatentKVPool)
        assert engine.kv.storage_pools[0].num_blocks == 33
        assert engine.runner.latent_kv_buffers[0].ckv.shape[0] == 33

        engine.add_request(
            GenerateRequest(
                request_id=RequestId("grown-a"),
                prompt=prompt_a,
                sampling=SamplingParams(temperature=0.0, max_tokens=4),
            )
        )
        engine.add_request(
            GenerateRequest(
                request_id=RequestId("grown-b"),
                prompt=prompt_b,
                sampling=SamplingParams(temperature=0.0, max_tokens=4),
            )
        )
        by_req: dict[str, list[int]] = {"grown-a": [], "grown-b": []}
        while engine.has_unfinished:
            for out in engine.step():
                if out.outputs and out.outputs[0].token_ids:
                    by_req[str(out.request_id)].extend(out.outputs[0].token_ids)
        assert by_req["grown-a"] == baseline_a
        assert len(by_req["grown-b"]) == 4

        # Shrink back and verify latent KV compaction keeps exact greedy output.
        assert engine.resize_kv_pool(20) == (19,)
        assert engine.runner.latent_kv_buffers[0].ckv.shape[0] == 20
        assert _generate_one("shrunk-a", prompt_a) == baseline_a
        engine.kv.check_integrity()
        assert_cache_released(engine)
    finally:
        engine.shutdown()


def test_rebind_releases_graph_and_updates_engine_and_async_llm_info(
    checkpoint: TinyCheckpoint,
) -> None:
    cfg = dataclasses.replace(
        tiny_engine_config(checkpoint.directory),
        cache=dataclasses.replace(tiny_engine_config(checkpoint.directory).cache, block_size=4),
    )
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    llm = AsyncLLM(engine)
    released = False

    class _FakeGraph:
        captured = True

        def release(self) -> None:
            nonlocal released
            released = True

    try:
        engine.runner._graph = _FakeGraph()  # type: ignore[assignment]  # synthetic captured graph
        engine.runner._extra_graph_bytes = 4096
        engine._cuda_graph = True

        assert engine.info.cuda_graph is True
        assert llm.info.cuda_graph is True
        old_ctx = engine.info.max_context_tokens

        old_usable = engine.kv.usable_counts[0]
        new_total = max(2, old_usable // 2) + 1
        engine.resize_kv_pool(new_total)

        assert released is True
        assert engine.runner.graph is None
        assert engine.runner.extra_graph_bytes == 0
        assert engine.info.cuda_graph is False
        assert llm.info.cuda_graph is False
        assert llm.info.max_context_tokens == engine.info.max_context_tokens
        assert llm.info.max_context_tokens <= old_ctx
    finally:
        engine.shutdown()


@pytest.mark.gpu
def test_gpu_resize_kv_pool_drops_cuda_graph_and_updates_info(
    checkpoint: TinyCheckpoint,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU resize graph test")
    from ayaka.configs.cache import CacheConfig
    from ayaka.configs.device import DeviceConfig

    base = tiny_engine_config(checkpoint.directory)
    cfg = dataclasses.replace(
        base,
        device=DeviceConfig(
            device="cuda",
            dtype=DType.FP16,
            backends=("torch",),
            cuda_graph=True,
            graph_buckets=(1,),
        ),
        cache=CacheConfig(block_size=4, num_blocks=33),
    )
    engine = build_engine(cfg, tokenizer=tiny_tokenizer())
    llm = AsyncLLM(engine)
    try:
        assert engine.runner.graph is not None
        assert engine.runner.graph.captured is True
        assert engine.info.cuda_graph is True
        assert llm.info.cuda_graph is True

        prompt = "gpu resize"
        expected = greedy_reference(checkpoint.state, checkpoint.config, [BOS, *prompt.encode()], 4)
        engine.add_request(
            GenerateRequest(
                request_id=RequestId("pre-resize"),
                prompt=prompt,
                sampling=SamplingParams(temperature=0.0, max_tokens=4),
            )
        )
        pre_tokens: list[int] = []
        while engine.has_unfinished:
            for out in engine.step():
                if out.outputs and out.outputs[0].token_ids:
                    pre_tokens.extend(out.outputs[0].token_ids)
        assert pre_tokens == expected

        engine.resize_kv_pool(49)
        assert engine.runner.graph is None
        assert engine.info.cuda_graph is False
        assert llm.info.cuda_graph is False
        assert llm.info.max_context_tokens == engine.info.max_context_tokens

        engine.add_request(
            GenerateRequest(
                request_id=RequestId("post-resize"),
                prompt=prompt,
                sampling=SamplingParams(temperature=0.0, max_tokens=4),
            )
        )
        post_tokens: list[int] = []
        while engine.has_unfinished:
            for out in engine.step():
                if out.outputs and out.outputs[0].token_ids:
                    post_tokens.extend(out.outputs[0].token_ids)
        assert post_tokens == expected
        engine.kv.check_integrity()
    finally:
        engine.shutdown()
