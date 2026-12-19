"""Resolve draft chains against direct recurrent execution."""

import pytest

pytest.importorskip("torch")

import torch

from ayaka.core.errors import BackendError
from ayaka.ops.backends.torch.linear_attention import LinearVerifyScratch, gated_delta_rule

pytestmark = pytest.mark.unit


def _draft(pool: torch.Tensor, generations: list[int] | None = None) -> LinearVerifyScratch:
    query = torch.ones(6, 1, 2)
    value = torch.arange(12, dtype=torch.float32).view(6, 1, 2)
    return LinearVerifyScratch(
        query,
        query,
        value,
        torch.zeros(6, 1),
        torch.full((6, 1), 0.5),
        pool,
        torch.tensor([2, 1, 0]),
        torch.tensor([0, 3, 5, 6]),
        slot_generations=generations,
    )


@pytest.mark.parametrize("counts", [(0, 0, 0), (1, 2, 0), (3, 2, 0), (2, 0, 0)])
def test_accepted_chains_match_prefill(counts: tuple[int, ...]) -> None:
    with torch.inference_mode():
        pool = torch.ones(4, 1, 2, 2)
        expected = pool.clone()
        draft = _draft(pool)
        for slot, start, count in [(2, 0, counts[0]), (1, 3, counts[1])]:
            if not count:
                continue
            query = torch.ones(count, 1, 2)
            value = torch.arange(12, dtype=torch.float32).view(6, 1, 2)[start : start + count]
            gated_delta_rule(
                query,
                query,
                value,
                torch.zeros(count, 1),
                torch.full((count, 1), 0.5),
                expected,
                torch.tensor([slot]),
                torch.tensor([0, count]),
                is_prefill=True,
                scale=None,
                use_qk_l2norm=True,
                out=torch.empty_like(value),
            )
        draft.commit(counts)
        torch.testing.assert_close(pool, expected)
        with pytest.raises(BackendError, match="resolved"):
            draft.commit(counts)


@pytest.mark.parametrize("counts", [(1,), (1, 3, 0), (1, -1, 0), (1, 2, 1), (1, True, 0)])
def test_reject_invalid_batch_before_any_write(counts: tuple[int, ...]) -> None:
    pool = torch.ones(4, 1, 2, 2)
    draft = _draft(pool)
    with pytest.raises(BackendError):
        draft.commit(counts)
    draft.discard()
    with pytest.raises(BackendError, match="resolved"):
        draft.commit((2, 1, 0))
    torch.testing.assert_close(pool, torch.ones_like(pool))


def test_reject_stale_state_before_writing_other_slots() -> None:
    pool = torch.ones(4, 1, 2, 2)
    draft = _draft(pool)
    pool[1].zero_()
    before = pool.clone()
    with pytest.raises(BackendError, match="changed"):
        draft.commit((2, 1, 0))
    torch.testing.assert_close(pool, before)


def test_recycled_zero_slot_rejects_entire_commit() -> None:
    pool = torch.zeros(4, 1, 2, 2)
    epochs = [0, 1, 1, 1]
    draft = _draft(pool, epochs)
    epochs[1] += 1
    with pytest.raises(BackendError, match="generation"):
        draft.commit((3, 2, 0))
    assert not torch.count_nonzero(pool)
    draft.discard()
    with pytest.raises(BackendError, match="resolved"):
        draft.commit((0, 0, 0))


def test_recycling_unrelated_slot_is_safe() -> None:
    pool = torch.zeros(4, 1, 2, 2)
    epochs = [0, 1, 1, 1]
    draft = _draft(pool, epochs)
    epochs[3] += 1
    draft.commit((3, 2, 0))
    assert torch.count_nonzero(pool[1])
