"""Unit tests for SphereIndex scoring, 1-hop successor co-fetch, and tool-call boundary safety."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from ayaka.kvcache.sparse_window import (
    SparseWindowController,
    apply_successor_cofetch,
    build_sphere_index,
    sphere_score_blocks,
)

pytestmark = pytest.mark.unit


@pytest.mark.unit
def test_sphere_index_sizing_and_scoring_modes() -> None:
    rng = np.random.default_rng(0)
    keys = rng.standard_normal((8, 16, 256)).astype(np.float32)
    summary = build_sphere_index(keys, rope_dim=64, include_minmax=True)

    # 256 // 2 + 4 (fp32 scale) + 2 (r_rope fp16) + 2 (r_nope fp16) = 136 B/block.
    assert summary.num_blocks == 8
    assert summary.bytes_per_block == 136

    query = keys[3].mean(axis=0).astype(np.float32)
    sphere_scores = sphere_score_blocks(query, summary, beta=0.10, mode="sphere")
    minmax_scores = sphere_score_blocks(query, summary, alpha=0.25, mode="minmax")

    assert sphere_scores.shape == (8,)
    assert minmax_scores.shape == (8,)
    assert int(np.argmax(sphere_scores)) == 3
    assert int(np.argmax(minmax_scores)) == 3


@pytest.mark.unit
def test_successor_cofetch_is_strictly_one_hop_and_skips_sink_local_inf_nan() -> None:
    raw = np.array(
        [
            100.0,  # block 0: sink (must not boost block 1)
            0.0,  # block 1: first sparse block
            10.0,  # block 2: high finite sparse block -> boosts block 3 ONLY (not block 4)
            -5.0,  # block 3: successor of block 2
            -5.0,  # block 4: 2 hops away -> must stay -5.0
            np.inf,  # block 5: +inf -> skipped
            -5.0,  # block 6: must stay -5.0
            -np.inf,  # block 7: -inf -> skipped
            -5.0,  # block 8: must stay -5.0
            np.nan,  # block 9: NaN -> skipped
            -5.0,  # block 10: must stay -5.0
            8.0,  # block 11: finite -> target block 12 is NaN (must stay NaN)
            np.nan,  # block 12: NaN target preserved
            9.0,  # block 13: last sparse block (block 14 is local -> must not boost block 14)
            -5.0,  # block 14: local block (untouched)
        ],
        dtype=np.float32,
    )
    snapshot = raw.copy()
    out = apply_successor_cofetch(raw, sink_blocks=1, local_blocks=1)

    # Input array must never be mutated.
    assert np.array_equal(raw, snapshot, equal_nan=True)

    # Sink block 0 does NOT boost sparse block 1.
    assert float(out[1]) == 0.0

    # Block 2 boosts block 3 to nextafter(10.0, -inf), strictly below 10.0.
    expected_b3 = float(np.nextafter(np.float32(10.0), np.float32(-np.inf)))
    assert float(out[3]) == expected_b3
    assert float(out[3]) < float(out[2])

    # Strictly 1 hop: block 4 must NOT receive block 2's score.
    assert float(out[4]) == -5.0

    # +inf, -inf, NaN sources do not propagate; NaN target is preserved.
    assert float(out[6]) == -5.0
    assert float(out[8]) == -5.0
    assert float(out[10]) == -5.0
    assert np.isnan(out[12])

    # Local block 14 is untouched.
    assert float(out[14]) == -5.0


@pytest.mark.unit
@pytest.mark.parametrize("boundary_offset", [14, 15])
def test_agentic_tool_call_boundary_at_offset_14_and_15_mod_16_cofetched(
    boundary_offset: int,
) -> None:
    """Regression test: ``<tool_call>\\n<function=`` straddling offset 14/15 mod 16.

    Places the tool-call opener at token offset ``14`` or ``15`` of block ``b`` (block_size=16)
    so the ``<function=`` continuation lands at offsets ``0..`` of block ``b + 1``. Without
    1-hop co-fetch, top-k sparse selection picks block ``b`` and distractor blocks while
    dropping ``b + 1``; with 1-hop co-fetch, both ``b`` and ``b + 1`` are always fetched.
    """
    block_size = 16
    num_blocks = 24
    head_dim = 64
    delimiter = "<tool_call>\n<function="
    prefix_block = 7
    continuation_block = prefix_block + 1
    assert boundary_offset in (14, 15)
    assert prefix_block * block_size + boundary_offset + len(delimiter) > (
        continuation_block * block_size
    )

    rng = np.random.default_rng(100 + boundary_offset)
    keys = rng.standard_normal((num_blocks, block_size, head_dim)).astype(np.float32) * 0.05

    # Query vector aligned with a clean unit direction representing the tool-call trigger.
    q_dir = np.zeros((head_dim,), dtype=np.float32)
    q_dir[0] = 1.0

    # Block 7 holds the trigger tokens starting at offset 14 or 15; give it the strongest score.
    keys[prefix_block, boundary_offset:, :] = 0.0
    keys[prefix_block, boundary_offset:, 0] = 40.0

    # Distractor blocks (blocks 11, 13, 15) score moderately high, outranking block 8 directly.
    for distractor in (11, 13, 15):
        keys[distractor, :, :] = 0.0
        keys[distractor, :, 0] = 2.0

    # Continuation block (block 8) holds the `<function=` payload whose key is orthogonal to q_dir.
    keys[continuation_block, :, :] = 0.0
    keys[continuation_block, :, 1] = 3.0

    summary = build_sphere_index(keys, rope_dim=16)

    # Budget: 2 sink + 3 sparse + 2 local.
    no_cofetch = SparseWindowController(
        block_size=block_size,
        sink_blocks=2,
        sparse_blocks=3,
        local_blocks=2,
        beta=0.10,
        cofetch_hops=0,
    )
    with_cofetch = SparseWindowController(
        block_size=block_size,
        sink_blocks=2,
        sparse_blocks=3,
        local_blocks=2,
        beta=0.10,
        cofetch_hops=1,
    )

    sel_without = no_cofetch.select_blocks(q_dir, summary)
    assert prefix_block in sel_without.sparse_indices
    assert continuation_block not in sel_without.sparse_indices

    sel_with = with_cofetch.select_blocks(q_dir, summary)
    assert prefix_block in sel_with.sparse_indices
    assert continuation_block in sel_with.sparse_indices
    assert len(sel_with.all_indices) <= with_cofetch.resident_window_blocks
    assert with_cofetch.resident_window_tokens == 7 * block_size


@pytest.mark.unit
def test_importing_sparse_window_and_ops_kvcache_does_not_import_torch() -> None:
    program = (
        "import sys\n"
        "import ayaka.kvcache.sparse_window\n"
        "import ayaka.ops.kvcache\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    result = subprocess.run(  # noqa: S603  # fixed argv, no external input
        [sys.executable, "-I", "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
