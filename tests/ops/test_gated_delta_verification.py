"""Compare draft chains with the full recurrent Torch reference."""

import pytest

torch = pytest.importorskip("torch")

from ayaka.core.errors import BackendError  # noqa: E402
from ayaka.ops.backends.torch.linear_attention import gated_delta_rule, gated_delta_verify  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("normalize", [False, True])
def test_variable_length_chains_match_prefill_without_overwriting_state(normalize: bool) -> None:
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(6, 2, 8, generator=generator)
    key = torch.randn(6, 2, 8, generator=generator)
    value = torch.randn(6, 4, 5, generator=generator)
    gate = -torch.rand(6, 4, generator=generator)
    beta = torch.rand(6, 4, generator=generator)
    live = torch.randn(4, 4, 8, 5, generator=generator)
    original = live.clone()
    slots = torch.tensor([2, 3, 0, 1])
    offsets = torch.tensor([0, 3, 3, 4, 6])
    expected = torch.empty_like(value)
    gated_delta_rule(
        query,
        key,
        value,
        gate,
        beta,
        live.clone(),
        slots,
        offsets,
        is_prefill=True,
        scale=None,
        use_qk_l2norm=normalize,
        out=expected,
    )
    actual, factors = gated_delta_verify(
        query, key, value, gate, beta, live, slots, offsets, use_qk_l2norm=normalize
    )
    torch.testing.assert_close(actual, expected)
    assert torch.equal(live, original)
    assert torch.count_nonzero(factors.updates[3]).item() == 0
    assert factors.keys.shape == (6, 4, 8)
    assert factors.updates.shape == value.shape


@pytest.mark.parametrize(
    ("slots", "offsets"),
    [
        ([1, 1], [0, 1, 2]),
        ([1, 3], [0, 1, 2]),
        ([1], [0, 1]),
        ([1, 2], [0, 3, 2]),
        ([1], [1, 2]),
        ([1], [0, 1, 2]),
    ],
)
def test_invalid_draft_metadata_cannot_modify_live_state(
    slots: list[int], offsets: list[int]
) -> None:
    rows = torch.ones(2, 1, 4)
    gate = torch.zeros(2, 1)
    state = torch.ones(3, 1, 4, 4)
    with pytest.raises(BackendError, match=r"slot|offsets"):
        gated_delta_verify(
            rows, rows, rows, gate, gate, state, torch.tensor(slots), torch.tensor(offsets)
        )
    assert torch.equal(state, torch.ones_like(state))


@pytest.mark.parametrize(("heads", "width", "value_width"), [(0, 4, 2), (1, 0, 2), (1, 4, 0)])
def test_empty_head_dimensions_are_invalid(heads: int, width: int, value_width: int) -> None:
    q = torch.ones(2, 1, width)
    v = torch.ones(2, heads, value_width)
    gate = torch.zeros(2, heads)
    pool = torch.ones(2, heads, width, value_width)
    with pytest.raises(BackendError, match="positive"):
        gated_delta_verify(q, q, v, gate, gate, pool, torch.tensor([1]), torch.tensor([0, 2]))


@pytest.mark.parametrize("name", ["bfloat16", "float16"])
def test_empty_chains_and_custom_scale_match_prefill(name: str) -> None:
    dtype = getattr(torch, name)
    q = torch.ones(3, 1, 4, dtype=dtype)
    v = torch.ones(3, 2, 2, dtype=dtype)
    gate = torch.zeros(3, 2)
    beta = torch.full_like(gate, 0.25)
    state = torch.zeros(6, 2, 4, 2)
    slots = torch.tensor([1, 2, 3, 4, 5])
    offsets = torch.tensor([0, 0, 1, 1, 3, 3])
    expected = torch.empty_like(v)
    gated_delta_rule(
        q,
        q,
        v,
        gate,
        beta,
        state.clone(),
        slots,
        offsets,
        is_prefill=True,
        scale=0.25,
        use_qk_l2norm=False,
        out=expected,
    )
    actual, _ = gated_delta_verify(
        q, q, v, gate, beta, state, slots, offsets, scale=0.25, use_qk_l2norm=False
    )
    torch.testing.assert_close(actual, expected)
    assert not torch.count_nonzero(state)
