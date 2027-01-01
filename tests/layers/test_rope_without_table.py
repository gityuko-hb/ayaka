"""A rotary embedding that computes the rows of each step instead of keeping a table."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.model import RopeScaling  # noqa: E402
from ayaka.layers.context import RotaryRows  # noqa: E402
from ayaka.layers.rope import RotaryEmbedding  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402

SCALINGS = {
    "plain": None,
    "llama3": RopeScaling(kind="llama3", factor=8.0, original_max_position_embeddings=8192),
    "yarn": RopeScaling(kind="yarn", factor=4.0, original_max_position_embeddings=32768),
}


def _pair(positions: int, width: int, scaling: str, device: str) -> tuple[Any, Any]:
    """The same embedding with its table and without."""
    ops = load_backend(["torch"], device=device, dtype=DType.BF16)
    with_table, without = (
        RotaryEmbedding(
            width,
            max_positions=positions,
            theta=1e6,
            scaling=SCALINGS[scaling],
            ops=ops,
            device=device,
        )
        for _ in range(2)
    )
    without.drop_table()
    return with_table, without


@pytest.mark.unit
@pytest.mark.parametrize("scaling", SCALINGS)
def test_a_rotation_without_the_table_is_the_same(scaling: str) -> None:
    with_table, without = _pair(5000, 32, scaling, "cpu")
    positions = torch.tensor([0, 1, 4999, 17, 17, 2048])
    q, k = torch.randn(6, 4, 48), torch.randn(6, 2, 48)
    expected = (q.clone(), k.clone())
    with_table(positions, *expected)
    without(positions, q, k)
    torch.testing.assert_close((q, k), expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(
        without.rotate_tensor(positions, k), with_table.rotate_tensor(positions, k)
    )


@pytest.mark.unit
def test_there_is_no_table_after_the_loader_has_filled_the_buffers() -> None:
    ops = load_backend(["torch"], device="cpu", dtype=DType.BF16)
    rotary = RotaryEmbedding(128, max_positions=2**22, theta=1e6, ops=ops, device="meta")
    rotary.drop_table()
    rotary.to_empty(device="cpu")
    rotary.reset_cache()
    assert rotary.cache.numel() == 0
    table, indices = rotary.rows(torch.tensor([2**22 - 1, 3]))
    assert table.shape == (2, 128)
    assert indices.tolist() == [0, 1]


@pytest.mark.unit
def test_the_layers_of_one_pass_share_rows_and_the_next_pass_computes_its_own() -> None:
    _, rotary = _pair(100, 8, "plain", "cpu")
    positions = torch.tensor([3, 4])
    step = RotaryRows()
    first = rotary.rows(positions, step.for_layer(0))[0]
    assert rotary.rows(positions, step.for_layer(1))[0] is first
    assert rotary.rows(positions, step.for_layer(5))[0] is first
    positions += 10  # as the runner does before it replays a graph or runs its context again
    second = rotary.rows(positions, step.for_layer(0))[0]
    assert torch.equal(second, rotary.rows(torch.tensor([13, 14]))[0])
    assert not torch.equal(second, first)
    other = torch.tensor([7, 8])
    assert rotary.rows(other, step.for_layer(1))[0] is not second


@pytest.mark.gpu
@pytest.mark.parametrize("scaling", SCALINGS)
def test_rows_have_the_bits_of_the_table_up_to_4m_positions(scaling: str) -> None:
    with_table, without = _pair(2**22, 32, scaling, "cuda")
    chosen = torch.randint(0, 2**22, (200_000,), device="cuda", dtype=torch.int32)
    positions = torch.cat([chosen, torch.tensor([0, 1, 2**22 - 1], device="cuda").int()])
    rows, indices = without.rows(positions)
    assert torch.equal(rows[indices.long()], with_table.cache[positions.long()])


@pytest.mark.gpu
def test_a_graph_computes_the_rows_of_the_positions_it_replays() -> None:
    with_table, without = _pair(100_000, 64, "plain", "cuda")
    positions = torch.zeros(4, dtype=torch.int32, device="cuda")
    source = torch.randn(4, 8, 64, dtype=torch.bfloat16, device="cuda")
    layers = [(torch.empty_like(source), torch.empty_like(source)) for _ in range(3)]
    step = RotaryRows()

    def body() -> None:
        for layer_id, (q, k) in enumerate(layers):
            q.copy_(source)
            k.copy_(source)
            without(positions, q, k, step.for_layer(layer_id))

    body()  # the warm-up, with the same context as the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    for values in ([1, 2, 3, 4], [99_999, 0, 65_536, 12]):
        positions.copy_(torch.tensor(values, dtype=torch.int32))
        graph.replay()
        torch.cuda.synchronize()
        expected = source.clone()
        with_table(positions, expected, source.clone())
        for q, k in layers:
            assert torch.equal(q, expected)
            assert torch.equal(k, expected)
