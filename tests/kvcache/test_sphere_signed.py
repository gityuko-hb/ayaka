"""Signed SphereIndex selection and safe pruning."""

from __future__ import annotations

import numpy as np
import pytest

from ayaka.kvcache.sparse_window import (
    SparseWindowController,
    build_sphere_index,
    sphere_score_blocks,
    sphere_upper_bounds,
)


@pytest.mark.unit
@pytest.mark.parametrize("split", [0, 7, 64, 256])
def test_pruning_in_original_frame(split: int) -> None:
    rng = np.random.default_rng(42)
    keys = rng.normal(size=(32, 16, 256)).astype(np.float32)
    keys[0] = 0
    keys[0, 0, 0] = 1
    keys[1:] += rng.normal(size=(31, 1, 256)).astype(np.float32) * 100
    index = build_sphere_index(keys, rope_dim=split)
    assert sphere_score_blocks(keys[0, 0], index)[0] < 1
    for q in keys[:, 0]:
        bound = sphere_upper_bounds(q, index)
        assert (bound >= (keys @ q).max(axis=1)).all()
        assert (bound >= (keys.astype(np.float64) @ q).max(axis=1)).all()


@pytest.mark.parametrize(
    "cuda", [pytest.param(False, marks=pytest.mark.unit), pytest.param(True, marks=pytest.mark.gpu)]
)
@pytest.mark.parametrize(
    ("capacity", "expected"),
    [
        (1, None),
        (2, [0, 7]),
        (3, [0, 2, 7]),
        (4, [0, 2, 3, 7]),
        (5, [0, 2, 3, 5, 7]),
        (8, [0, 1, 2, 3, 5, 6, 7]),
    ],
)
def test_signed_selection(cuda: bool, capacity: int, expected: list[int] | None) -> None:
    keys = np.zeros((8, 16, 64), dtype=np.float32)
    keys[:, :, 0] = np.array([0, 0, 0, -10, 0, 4, 4, 0], dtype=np.float32)[:, None]
    raw = build_sphere_index(keys, rope_dim=7)
    keys[1, 15, 0] = 80
    sealed = build_sphere_index(keys, rope_dim=7)
    q = np.eye(64, dtype=np.float32)[0]
    ids = np.array([1, 2, -1, 3, 0, 5, 6, -7], dtype=np.int32)
    ctrl = SparseWindowController(sink_blocks=1, local_blocks=1, sparse_blocks=8)
    sel = ctrl.select_blocks(q, raw, block_table=ids, sealed=sealed, max_selected=capacity)
    assert sel.use_full_attention == (expected is None)
    if expected is not None:
        assert list(sel.all_indices) == expected
    assert not ctrl.select_blocks(q, raw, block_table=ids[:0]).all_indices
    with pytest.raises(ValueError, match="physical"):
        ctrl.select_blocks(q, raw, block_table=ids)
    if not cuda:
        return
    import torch

    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("requires native CUDA library")
    table = torch.tensor(ids, device="cuda").repeat(2, 1)
    counts = torch.empty(2, device="cuda", dtype=torch.int32)
    output = counts.new_empty((2, capacity))
    query = torch.tensor(q, device="cuda").repeat(2, 1)
    pools = [
        torch.tensor(x, device="cuda")
        for x in (
            raw.recovered_centroids(),
            sealed.recovered_centroids(),
            raw.radii(),
            sealed.radii(),
        )
    ]
    lengths = counts.new_tensor([8, 0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        kernels.sphere_topk_cofetch(
            query,
            pools[0],
            table,
            lengths,
            output,
            counts,
            top_k=8,
            sink_blocks=1,
            local_blocks=1,
            sealed_centroids=pools[1],
            radii=pools[2],
            sealed_radii=pools[3],
            rope_dim=7,
        )
    graph.replay()
    assert counts.tolist() == [-1 if expected is None else len(expected), 0]
    assert output[0].tolist() == (expected or []) + [-1] * (capacity - len(expected or []))
    assert output[1].tolist() == [-1] * capacity
    table[0, 2] = -2147483648
    graph.replay()
    assert counts.tolist() == [-2, 0]
