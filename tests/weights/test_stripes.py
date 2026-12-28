"""Stripes cover the tensors they are asked for once, whatever the layout of the files."""

from __future__ import annotations

from pathlib import Path

import pytest

from ayaka.utils.dtypes import DType
from ayaka.weights.spec import TensorSpec
from ayaka.weights.stripes import plan_stripes, split_tensor
from ayaka.weights.tensor import TensorRef

pytestmark = pytest.mark.unit

A, B = Path("a.safetensors"), Path("b.safetensors")


def _ref(name: str, offset: int, nbytes: int, path: Path = A) -> TensorRef:
    return TensorRef(TensorSpec(name, (nbytes,), DType.UINT8), path, offset)


def test_neighbours_share_a_stripe_until_it_is_full() -> None:
    refs = [_ref(f"t{at}", 100 + 40 * at, 40) for at in range(5)]
    pieces = [piece for ref in refs for piece in split_tensor(ref.name, ref, row_bytes=None)]
    stripes = plan_stripes(reversed(pieces), limit=100)
    assert [(s.offset, s.nbytes) for s in stripes] == [(100, 80), (180, 80), (260, 40)]
    assert [p.name for s in stripes for p in s.pieces] == ["t0", "t1", "t2", "t3", "t4"]


def test_files_and_wide_gaps_end_a_stripe() -> None:
    refs = [_ref("near", 0, 10), _ref("gap", 20, 10), _ref("far", 2**22, 10), _ref("b", 30, 5, B)]
    pieces = [piece for ref in refs for piece in split_tensor(ref.name, ref, row_bytes=None)]
    stripes = plan_stripes(pieces, limit=2**30)
    assert [(s.path, s.offset, s.nbytes) for s in stripes] == [
        (A, 0, 30),
        (A, 2**22, 10),
        (B, 30, 5),
    ]


@pytest.mark.parametrize("limit", [1, 7, 24, 25, 1000])
def test_a_large_tensor_is_cut_between_rows_only(limit: int) -> None:
    ref = _ref("big", 11, 12 * 9)
    pieces = list(split_tensor("big", ref, row_bytes=12, limit=limit))
    assert all(piece.start % 12 == 0 and piece.nbytes % 12 == 0 for piece in pieces)
    assert [piece.start for piece in pieces[1:]] == [p.start + p.nbytes for p in pieces[:-1]]
    assert sum(piece.nbytes for piece in pieces) == ref.nbytes
    assert max(piece.nbytes for piece in pieces) <= max(limit, 12)
    assert pieces[0].is_whole == (len(pieces) == 1)


def test_a_tensor_that_must_arrive_whole_may_exceed_the_limit() -> None:
    [piece] = split_tensor("t", _ref("t", 0, 500), row_bytes=None, limit=100)
    [stripe] = plan_stripes([piece], limit=100)
    assert piece.is_whole
    assert stripe.nbytes == 500


def test_nothing_is_read_for_an_empty_tensor() -> None:
    assert plan_stripes(split_tensor("t", _ref("t", 0, 0), row_bytes=None)) == []
