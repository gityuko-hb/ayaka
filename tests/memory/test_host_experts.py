"""Experts evaluated on the host: their values, and the captured step that waits for them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.memory import _native_paged_pool as native  # noqa: E402
from ayaka.memory.expert_pool import PagedExpertPool  # noqa: E402
from ayaka.utils.split_graph import SplitGraph  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import Callable

_HIDDEN, _INNER, _EXPERTS = 256, 128, 12

type _Layer = tuple[Any, tuple[Any, Any], tuple[Any, Any]]


def _pool(slots: int, layers: int, device: str) -> PagedExpertPool:
    return PagedExpertPool(
        slots, layers, _EXPERTS, _HIDDEN, _INNER, dtype=torch.bfloat16, device=device, fp8=True
    )


def _layer(pool: PagedExpertPool, seed: int) -> _Layer:
    """The slab of one layer of random experts, and its weight and scale views."""
    generator = torch.Generator().manual_seed(seed)

    def fp8(*shape: int) -> Any:
        return torch.randn(shape, generator=generator).to(torch.float8_e4m3fn)

    def scale(*shape: int) -> Any:
        return torch.rand(shape, generator=generator) * 0.05 + 0.01

    slab, views, scales = pool.pack_host_slab(
        fp8(_EXPERTS, 2 * _INNER, _HIDDEN),
        fp8(_EXPERTS, _HIDDEN, _INNER),
        scales=(
            scale(_EXPERTS, 2 * _INNER // 128, _HIDDEN // 128),
            scale(_EXPERTS, _HIDDEN // 128, _INNER // 128),
        ),
    )
    assert scales is not None
    return slab, views, scales


def _reference(layer: _Layer, expert: int, rows: Any) -> Any:
    """The expert in float64, with the BF16 activation the kernels hand from one product on."""

    def weight(index: int) -> Any:
        scale = layer[2][index][expert].double()
        full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return layer[1][index][expert].double() * full

    both = rows.double() @ weight(0).T
    gate, up = both[:, :_INNER], both[:, _INNER:]
    act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    return act.double() @ weight(1).T


def _assert_close(actual: Any, expected: Any) -> None:
    error = (actual.double().cpu() - expected.double().cpu()).abs().max()
    assert float(error) <= 0.01 * float(expected.abs().max())


@pytest.mark.unit
@pytest.mark.parametrize("threads", [1, 3])
def test_host_experts_match_a_double_precision_reference(threads: int) -> None:
    if not native.host_experts_available():
        pytest.skip("ayaka_cuda_kernels not built")
    pool = _pool(2, 1, "cpu")
    layer = _layer(pool, 5)
    handle = native.host_experts_create(_HIDDEN, _INNER, pool._layout[1:], threads)
    assert handle is not None
    try:
        for count in range(1, native.HOST_EXPERT_ROWS + 1):
            rows = torch.randn((count, _HIDDEN), generator=torch.Generator().manual_seed(count))
            rows = rows.to(torch.bfloat16)
            out = native.host_experts_run(handle, layer[0], rows)
            assert out.shape == (_EXPERTS, count, _HIDDEN)
            for expert in range(_EXPERTS):
                _assert_close(out[expert], _reference(layer, expert, rows))
    finally:
        native.host_experts_destroy(handle)


@pytest.mark.unit
def test_host_experts_need_a_device_pool_of_fp8_experts() -> None:
    assert not _pool(2, 1, "cpu").use_host_experts(2)


@pytest.mark.unit
def test_an_expert_that_was_popular_long_ago_goes_first() -> None:
    pool = _pool(2, 1, "cpu")
    _, views, scales = _layer(pool, 5)

    def use(expert: int, times: int) -> None:
        for _ in range(times):
            pool.stage_experts(0, [expert], *views, scales=scales)

    use(0, 6)
    use(1, 1)
    use(2, 1)  # six uses still outweigh the one of expert 1
    assert [pool.slot_of(0, expert) > 0 for expert in range(3)] == [True, False, True]
    use(2, 24)  # a use counts half as much after 2 * 2 more
    use(1, 1)
    assert [pool.slot_of(0, expert) > 0 for expert in range(3)] == [False, True, True]


@pytest.mark.gpu
def test_native_and_python_scores_stay_the_same() -> None:
    if not native.is_available():
        pytest.skip("ayaka_cuda_kernels not built")
    layers = 3
    pools = _pool(14, layers, "cuda"), _pool(14, layers, "cuda")
    slabs = [_layer(pools[0], seed) for seed in range(layers)]
    generator = torch.Generator().manual_seed(9)
    stream = int(torch.cuda.current_stream().cuda_stream)
    routed = torch.empty(4, dtype=torch.int32, pin_memory=True)
    chosen = torch.empty(4, dtype=torch.int32, pin_memory=True)
    for _ in range(200):
        for index, (slab, views, scales) in enumerate(slabs):
            # Some experts are much more popular than others.
            picks = (torch.rand(4, generator=generator) ** 2 * _EXPERTS).to(torch.int32)
            routed.copy_(picks)
            expected = pools[0]._assign_slots(index, picks.tolist(), *views, scales)
            pools[1]._ensure_cpp_state()
            handle, target = pools[1]._cpp_pool, pools[1]._slab
            assert handle is not None
            assert target is not None
            status = native.paged_pool_assign_and_copy(
                handle,
                index,
                routed.data_ptr(),
                4,
                chosen.data_ptr(),
                target.data_ptr(),
                slab.data_ptr(),
                pools[1].slab_bytes,
                stream,
            )
            assert status == 0
            assert chosen.tolist() == expected
    torch.cuda.synchronize()
    pools[1]._ensure_python_state()
    assert pools[1]._scores == pools[0]._scores
    assert pools[1]._last_touch == pools[0]._last_touch
    assert pools[1].stats() == pools[0].stats()


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_a_captured_step_waits_for_the_experts_of_the_host() -> None:
    pytest.importorskip("triton")
    if not native.host_experts_available():
        pytest.skip("ayaka_cuda_kernels not built")
    from ayaka.ops.backends.triton.moe_offload import triton_indexed_moe_rows

    layers, rows, top_k = 3, 2, 4
    pool = _pool(9, layers, "cuda")  # the 24 routes of a step never fit
    slabs = [_layer(pool, seed) for seed in range(layers)]
    assert pool.use_host_experts(2)

    x = torch.zeros((rows, _HIDDEN), dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros((layers, rows, top_k), dtype=torch.int32, device="cuda")
    weights = torch.zeros((layers, rows, top_k), dtype=torch.float32, device="cuda")
    out = torch.zeros((layers, rows, _HIDDEN), dtype=torch.bfloat16, device="cuda")
    steps = SplitGraph(None)
    unused: Callable[..., Any] = torch.zeros

    def step() -> None:
        for index, (slab, views, scales) in enumerate(slabs):
            out[index] = pool.dispatch_split(
                index,
                x,
                *views,
                weights[index],
                ids[index],
                unused,
                split=steps.split,
                scales=scales,
                indexed_rows=triton_indexed_moe_rows,
                host_slab=slab,
            )

    pool.graph_rows = rows
    step()  # compiles the kernels outside the capture
    steps.capture(step)
    assert steps.fuse(pool.native_replay)

    generator = torch.Generator().manual_seed(4)
    before = pool.stats()
    for active in (rows,) * 12 + (1,) * 4:
        new_x = torch.randn((rows, _HIDDEN), generator=generator).to(torch.bfloat16)
        new_ids = torch.randint(
            0, _EXPERTS, ids.shape, dtype=torch.int32, generator=generator, device="cpu"
        )
        new_weights = torch.rand(weights.shape, generator=generator)
        x.copy_(new_x)
        ids.copy_(new_ids)
        weights.copy_(new_weights)
        pool.graph_rows = active
        steps.replay()
        result = out.cpu()
        for index, layer in enumerate(slabs):
            for row in range(active):
                values = [
                    _reference(layer, int(e), new_x[row : row + 1]) for e in new_ids[index, row]
                ]
                expected = sum(
                    w * v for w, v in zip(new_weights[index, row].tolist(), values, strict=True)
                )
                _assert_close(result[index, row : row + 1], expected)
            assert not result[index, active:].any()

    after, done = pool.stats(), pool.replay_stats()
    assert done.runs == 16
    assert done.stalls == 0
    assert 0 < done.admitted <= done.host_experts
    assert after.host_compute_calls == done.host_experts
    assert after.misses - before.misses <= done.host_experts
    assert after.uploaded_bytes - before.uploaded_bytes == pytest.approx(
        (after.misses - before.misses - done.host_experts + done.admitted) * pool.slab_bytes
    )

    # The slots hold what the pool says, and a replay without host experts still works.
    pool._ensure_python_state()
    torch.cuda.synchronize()
    slab_view = pool._slab
    assert slab_view is not None
    for (layer_id, expert), slot in pool._key_to_slot.items():
        assert torch.equal(slab_view[slot].cpu(), slabs[layer_id][0][expert])
    assert not pool.use_host_experts(0)
