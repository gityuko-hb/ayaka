"""Correctness of the eager, shared host expert cache at layer boundaries."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.memory.expert_pool import ExpertPool, PagedExpertPool  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402


def _pair(pool: ExpertPool, seed: int) -> tuple[MoEBlock, MoEBlock]:
    device = pool.gate_up.device.type
    dtype = DType.FP32 if device == "cpu" else DType.BF16
    ops = load_backend(["torch"], device=device, dtype=dtype)

    def block(cache: ExpertPool | None) -> MoEBlock:
        return MoEBlock(
            16,
            12,
            6,
            2,
            renormalize=True,
            ops=ops,
            dtype=pool.gate_up.dtype,
            device=device,
            expert_pool=cache,
        )

    fused = block(None)
    generator = torch.Generator().manual_seed(seed)
    for param in fused.parameters():
        param.copy_(torch.randn(param.shape, generator=generator) / 4)
    cached = block(pool)
    cached.load_state_dict(fused.state_dict())
    return fused, cached


@pytest.mark.unit
@pytest.mark.parametrize("capacity", [1, 2, 6])
@pytest.mark.parametrize("rows", [0, 1, 4, 5, 32, 33])
def test_cache_matches_all_three_fused_strategies(capacity: int, rows: int) -> None:
    pool = ExpertPool(capacity, 16, 12, device="cpu", dtype=torch.float32)
    fused, cached = _pair(pool, 21)
    x = torch.randn(1, rows, 16, generator=torch.Generator().manual_seed(77))
    for _ in range(2):
        torch.testing.assert_close(cached(x), fused(x), atol=1e-5, rtol=1e-5)


@pytest.mark.unit
def test_one_pool_evicts_across_layers_and_invalidates_on_reload() -> None:
    pool = ExpertPool(2, 16, 12, device="cpu", dtype=torch.float32)
    first, a = _pair(pool, 1)
    second, b = _pair(pool, 2)
    x = torch.randn(1, 16).repeat(3, 1)
    for fused, cached in ((first, a), (first, a), (second, b), (first, a)):
        assert torch.equal(cached(x), fused(x))
    assert (pool.hits, pool.misses) == (2, 6)
    assert pool.uploaded_bytes == 6 * 3 * 16 * 12 * 4
    a.load_state_dict(second.state_dict())
    assert torch.equal(a(x), second(x))
    assert (pool.hits, pool.misses) == (0, 2)


@pytest.mark.unit
def test_mixed_batch_consumes_hits_before_slot_reuse() -> None:
    pool = ExpertPool(2, 1, 1, device="cpu", dtype=torch.float32)
    gate_up = torch.arange(8, dtype=torch.float32).reshape(4, 2, 1)
    down = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1)

    def step(ids: list[int]) -> list[list[int]]:
        routes: list[list[int]] = []
        for positions, slots in pool.batches(
            "L", gate_up, down, torch.tensor([ids], dtype=torch.int32)
        ):
            expected = [ids[i] for i in positions.tolist()]
            assert pool.down[slots.long()].flatten().tolist() == expected
            routes.append(positions.tolist())
        return routes

    assert step([0, 1]) == [[0, 1]]
    assert step([0]) == [[0]]
    assert step([2]) == [[0]]
    assert step([3, 0, 3, 1, 2]) == [[1, 4], [0, 2, 3]]
    assert (pool.hits, pool.misses) == (3, 5)
    with pytest.raises(ValueError, match="outside"):
        step([-1])


@pytest.mark.unit
def test_incompatible_cache_is_refused() -> None:
    with pytest.raises(ValueError, match="slots"):
        ExpertPool(0, 16, 12, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="layout"):
        _pair(ExpertPool(2, 16, 10, device="cpu", dtype=torch.float32), 4)


@pytest.mark.gpu
@pytest.mark.parametrize("capacity", [1, 3, 6])
def test_bf16_decode_matches_fused_across_layers(capacity: int) -> None:
    pool = ExpertPool(capacity, 16, 12, device="cuda", dtype=torch.bfloat16)
    layers = [_pair(pool, seed) for seed in (33, 44)]
    generator = torch.Generator().manual_seed(11)
    for count in (1, 4, 1):
        x = torch.randn(count, 16, generator=generator).to(device="cuda", dtype=torch.bfloat16)
        for fused, cached in layers:
            assert cached.experts.down_proj.device.type == "cpu"
            assert torch.equal(cached(x), fused(x))
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="owning"):
        layers[0][1](x)


@pytest.mark.unit
def test_mixed_routes_stay_together_when_they_fit() -> None:
    pool = ExpertPool(3, 1, 1, device="cpu", dtype=torch.float32)
    gate_up = torch.arange(8, dtype=torch.float32).reshape(4, 2, 1)
    down = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1)
    for ids in ([0, 1, 2], [3, 0, 3, 1]):
        routes = torch.tensor([ids], dtype=torch.int32)
        [(indices, slots)] = list(pool.batches("L", gate_up, down, routes))
        assert torch.equal(pool.down[slots.long()].flatten(), routes.flatten()[indices])
    assert (pool.hits, pool.misses) == (2, 4)


@pytest.mark.unit
def test_frequency_eviction_protects_the_whole_routed_group() -> None:
    pool = ExpertPool(2, 1, 1, device="cpu", dtype=torch.float32, eviction="lfu")
    gate_up = torch.ones((6, 2, 1))
    down = torch.arange(6, dtype=torch.float32).view(6, 1, 1)

    def route(experts: list[int]) -> None:
        visited: list[int] = []
        for positions, slots in pool.batches(
            "layer", gate_up, down, torch.tensor([experts], dtype=torch.int32)
        ):
            selected = [experts[index] for index in positions.tolist()]
            assert pool.down[slots.long()].flatten().tolist() == selected
            visited.extend(positions.tolist())
        assert sorted(visited) == list(range(len(experts)))

    for _ in range(4):
        route([0])
    route([1])
    route([2])
    hits = pool.hits
    route([0])
    assert pool.hits == hits + 1
    route([2, 3])
    route([4, 5, 4, 0, 1])
    pool.clear()
    assert (pool.hits, pool.misses, pool.uploaded_bytes) == (0, 0, 0)
    route([5, 3])


@pytest.mark.unit
@pytest.mark.parametrize("capacity", [1, 2, 3])
def test_frequency_eviction_matches_resident_execution_after_reload(capacity: int) -> None:
    pool = ExpertPool(capacity, 16, 12, device="cpu", dtype=torch.float32, eviction="lfu")
    first, cached_first = _pair(pool, 11)
    second, cached_second = _pair(pool, 17)
    rows = torch.randn(8, 16, generator=torch.Generator().manual_seed(10))
    for resident, cached in ((first, cached_first), (second, cached_second), (first, cached_first)):
        torch.testing.assert_close(cached(rows), resident(rows), rtol=1e-5, atol=1e-5)
    cached_first.load_state_dict(second.state_dict())
    torch.testing.assert_close(cached_first(rows), second(rows), rtol=1e-5, atol=1e-5)


@pytest.mark.unit
def test_frequency_is_local_to_resident_layer_and_expert() -> None:
    pool = ExpertPool(2, 1, 1, device="cpu", dtype=torch.float32, eviction="lfu")

    def route(layer: int, expert: int) -> None:
        weights = torch.arange(3, dtype=torch.float32).view(3, 1, 1) + 10 * layer
        for _, slots in pool.batches(
            layer, torch.ones((3, 2, 1)), weights, torch.tensor([[expert]], dtype=torch.int32)
        ):
            assert pool.down[slots.long()].item() == 10 * layer + expert

    for _ in range(3):
        route(0, 0)
    route(1, 0)
    route(1, 1)
    for _ in range(4):
        route(1, 1)
    route(1, 2)
    misses = pool.misses
    route(1, 1)
    assert pool.misses == misses
    route(0, 0)
    assert pool.misses == misses + 1


@pytest.mark.unit
def test_prompt_chunks_reuse_paged_experts_and_keep_the_ones_decode_uses() -> None:
    layers, experts, capacity = 4, 8, 20
    pool = PagedExpertPool(
        capacity,
        layers,
        experts,
        4,
        8,
        dtype=torch.float32,
        device="cpu",
        host_compute_max_rows=0,
    )
    gate_up, down = torch.zeros(experts, 16, 4), torch.zeros(experts, 4, 8)

    def step(ids: list[list[int]]) -> int:
        """Run ``ids`` through every layer and return how many experts were already in a slot."""
        before = pool.stats().hits
        for layer in range(layers):
            routes = torch.tensor(ids, dtype=torch.int32)
            pool.dispatch_exact(
                layer,
                torch.zeros(len(ids), 4),
                gate_up,
                down,
                torch.ones(routes.shape),
                routes,
                lambda rows, *_: rows,
            )
        return pool.stats().hits - before

    chunk = [[expert, (expert + 1) % experts] for expert in range(experts)]
    assert step(chunk) == 0
    # 32 experts take turns in 20 slots: evicting the least recently used one would never hit. Only
    # the slots of the layer being filled change hands, so the others are still there next time.
    assert min(step(chunk) for _ in range(6)) >= capacity - experts

    step([[0, 1]])
    step(chunk)
    assert step([[0, 1]]) == 2 * layers


@pytest.mark.unit
def test_native_controller_returns_what_a_prompt_chunk_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ayaka.memory import _native_paged_pool as native

    pool = PagedExpertPool(
        8, 1, 8, 4, 8, dtype=torch.float32, device="cpu", host_compute_max_rows=0
    )
    gate_up, down = torch.zeros(8, 16, 4), torch.zeros(8, 4, 8)
    chunk = [[0, 1], [2, 3], [4, 5], [6, 7]]
    for ids in (chunk[:1], chunk):  # a decode step, then a prompt chunk
        routes = torch.tensor(ids, dtype=torch.int32)
        weights = torch.ones(routes.shape)
        pool.dispatch_exact(
            0, torch.zeros(len(ids), 4), gate_up, down, weights, routes, lambda rows, *_: rows
        )
    scores, stamps = dict(pool._scores), dict(pool._last_touch)
    assert max(stamps.values()) < 0 < max(scores.values())

    held: list[Any] = []

    def push(_handle: Any, *state: Any, **counters: int) -> None:
        held.extend([[tensor.clone() for tensor in state[:3]], tuple(counters.values())])

    def pull(_handle: Any, *state: Any) -> tuple[int, ...]:
        for target, source in zip(state, held[0], strict=True):
            target.copy_(source)
        return held[1]

    monkeypatch.setattr(native, "paged_pool_push_state", push)
    monkeypatch.setattr(native, "paged_pool_pull_state", pull)
    monkeypatch.setattr(pool, "_cpp_pool", 1)
    pool._ensure_cpp_state()
    pool._ensure_python_state()
    monkeypatch.setattr(pool, "_cpp_pool", None)
    assert (pool._scores, pool._last_touch) == (scores, stamps)


@pytest.mark.unit
def test_native_controller_receives_every_table_and_no_stale_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ayaka.memory import _native_paged_pool as native

    class Source:
        def read_expert(self, layer_idx: int, expert_id: int, memory: Any) -> None:
            raise AssertionError("nothing is read while the tables are handed over")

    layers, experts = 3, 5
    pool = PagedExpertPool(
        6, layers, experts, 4, 8, dtype=torch.float32, device="cpu", contiguous=True
    )
    pool.attach_source(Source(), owned=[(2, 4), (0, 1)])
    pushed: list[tuple[list[Any], dict[str, int]]] = []

    def push(_handle: Any, *state: Any, **counters: int) -> None:
        pushed.append(([table.clone() for table in state], counters))

    monkeypatch.setattr(native, "paged_pool_push_state", push)

    def hand_over() -> None:
        monkeypatch.setattr(pool, "_cpp_pool", 1)
        pool._ensure_cpp_state()
        monkeypatch.setattr(pool, "_cpp_pool", None)
        pool._cpp_active = False
        tables, counters = pushed[-1]
        wanted = (
            pool._key_to_slot,
            pool._scores,
            pool._last_touch,
            dict.fromkeys(pool._pinned | pool._owned.keys(), 1),
        )
        for table, entries in zip(tables, wanted, strict=True):
            expected = [entries.get((la, ex), 0) for la in range(layers) for ex in range(experts)]
            assert table.tolist() == expected
        assert counters["step_clock"] == pool._step_clock

    pool._key_to_slot |= {(1, 0): 3, (2, 3): 5}
    pool._pinned.add((1, 0))
    pool._touch((1, 0))
    pool._touch((2, 3), scan=True)
    pool._touch((0, 4))  # used, then evicted: a score without a slot
    assert min(pool._last_touch.values()) < 0 < max(pool._scores.values())
    hand_over()

    # The buffers are used again: what left the pool must not be there the second time.
    del pool._key_to_slot[1, 0], pool._scores[1, 0], pool._last_touch[1, 0]
    pool._pinned.clear()
    hand_over()
