"""The gated delta prefill in chunks, and a decode step on a GPU, against a token loop in FP64."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.ops.backends.torch import linear_attention  # noqa: E402
from ayaka.ops.backends.torch.linear_attention import (  # noqa: E402
    causal_conv1d,
    gated_delta_rule,
)

KEY_HEADS, VALUE_HEADS, DIM = 4, 8, 32


def _inputs(rows: int, *, dtype: Any, device: str, seed: int) -> tuple[Any, Any, Any, Any]:
    """Queries, keys, values and learning rates of ``rows`` tokens."""
    torch.manual_seed(seed)
    q, k = (torch.randn(rows, KEY_HEADS, DIM, dtype=dtype, device=device) for _ in range(2))
    v = torch.randn(rows, VALUE_HEADS, DIM, dtype=dtype, device=device)
    return q, k, v, torch.sigmoid(torch.randn(rows, VALUE_HEADS, device=device))


def _token_loop(
    inputs: tuple[Any, Any, Any, Any], g: Any, state: Any, rows: slice = slice(None)
) -> tuple[Any, Any]:
    """The recurrence over ``rows`` one token at a time: the outputs and the last state."""
    q, k, v, beta, g = (t[rows].double().cpu() for t in (*inputs, g))
    state = state.double().cpu()
    repeat = VALUE_HEADS // KEY_HEADS
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * DIM**-0.5
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q, k = q.repeat_interleave(repeat, dim=1), k.repeat_interleave(repeat, dim=1)
    out = []
    for t in range(q.shape[0]):
        state = state * torch.exp(g[t])[:, None, None]
        error = v[t] - torch.einsum("hk,hkv->hv", k[t], state)
        state = state + beta[t][:, None, None] * torch.einsum("hk,hv->hkv", k[t], error)
        out.append(torch.einsum("hk,hkv->hv", q[t], state))
    return torch.stack(out), state


def _run(inputs: Any, g: Any, state: Any, slots: list[int], offsets: list[int] | None) -> Any:
    q, k, v, beta = inputs
    out = torch.empty_like(v)
    gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        state,
        torch.tensor(slots, dtype=torch.int32, device=q.device),
        torch.tensor(offsets or [], dtype=torch.int32, device=q.device),
        is_prefill=offsets is not None,
        scale=None,
        use_qk_l2norm=True,
        out=out,
    )
    return out


@pytest.mark.unit
@pytest.mark.parametrize("rows", [8, 64, 95, 193])
@pytest.mark.parametrize("sharpest", [0.01, 8.0, 60.0])
def test_a_chunked_prefill_equals_the_token_loop(rows: int, sharpest: float) -> None:
    inputs = _inputs(rows, dtype=torch.float32, device="cpu", seed=rows)
    g = -torch.rand(rows, VALUE_HEADS) * sharpest
    state = torch.randn(3, VALUE_HEADS, DIM, DIM) * 0.25
    expected, last = _token_loop(inputs, g, state[2])
    untouched = state[1].clone()
    out = _run(inputs, g, state, [2], [0, rows])
    torch.testing.assert_close(out.double(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(state[2].double(), last, atol=2e-5, rtol=2e-5)
    assert torch.equal(state[1], untouched)


@pytest.mark.unit
@pytest.mark.parametrize(("growth", "chunked"), [(0.5, True), (0.7, False)])
def test_a_growing_state_is_chunked_only_while_it_cannot_overflow(
    monkeypatch: pytest.MonkeyPatch, growth: float, chunked: bool
) -> None:
    calls: list[int] = []
    original = linear_attention._gdn_prefill_chunked

    def counted(*args: Any) -> Any:
        calls.append(int(args[0].shape[0]))
        return original(*args)

    monkeypatch.setattr(linear_attention, "_gdn_prefill_chunked", counted)
    inputs = _inputs(96, dtype=torch.float32, device="cpu", seed=5)
    g = (torch.rand(96, VALUE_HEADS) * 2 - 1) * growth
    g[0, 0] = growth
    state = torch.randn(2, VALUE_HEADS, DIM, DIM) * 0.1
    expected, last = _token_loop(inputs, g, state[1])
    out = _run(inputs, g, state, [1], [0, 96])
    assert bool(calls) == chunked
    torch.testing.assert_close(out.double(), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(state[1].double(), last, atol=1e-4, rtol=1e-4)


@pytest.mark.unit
def test_requests_of_one_step_keep_their_own_state() -> None:
    inputs = _inputs(80, dtype=torch.float32, device="cpu", seed=9)
    g = -torch.rand(80, VALUE_HEADS)
    state = torch.randn(4, VALUE_HEADS, DIM, DIM) * 0.1
    start = state.clone()
    out = _run(inputs, g, state, [3, 0, 1], [0, 70, 75, 80])  # chunked, padding, token loop
    for slot, begin, end in ((3, 0, 70), (1, 75, 80)):
        expected, last = _token_loop(inputs, g, start[slot], slice(begin, end))
        torch.testing.assert_close(out[begin:end].double(), expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(state[slot].double(), last, atol=2e-5, rtol=2e-5)
    assert not out[70:75].any()


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [257, 1024])
def test_a_chunked_prefill_on_a_gpu_equals_the_token_loop(rows: int) -> None:
    inputs = _inputs(rows, dtype=torch.bfloat16, device="cuda", seed=7)
    g = -torch.rand(rows, VALUE_HEADS, device="cuda") * 2.0
    state = torch.randn(2, VALUE_HEADS, DIM, DIM, device="cuda") * 0.1
    expected, last = _token_loop(inputs, g, state[1])
    out = _run(inputs, g, state, [1], [0, rows])
    # The output is rounded to BF16; the state stays in FP32.
    torch.testing.assert_close(out.double().cpu(), expected, atol=4e-3, rtol=4e-3)
    torch.testing.assert_close(state[1].double().cpu(), last, atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:.*AnnAssign.*:DeprecationWarning")
def test_a_decode_step_of_the_torch_backend_on_a_gpu() -> None:
    pytest.importorskip("triton")
    inputs = _inputs(2, dtype=torch.bfloat16, device="cuda", seed=61)
    g = -torch.rand(2, VALUE_HEADS, device="cuda") * 0.5
    state = torch.randn(3, VALUE_HEADS, DIM, DIM, device="cuda") * 0.1
    start = state.clone()
    out = _run(inputs, g, state, [1, 2], None)
    for row in range(2):
        expected, last = _token_loop(inputs, g, start[row + 1], slice(row, row + 1))
        actual = out[row : row + 1].double().cpu()
        torch.testing.assert_close(actual, expected, atol=4e-3, rtol=4e-3)
        torch.testing.assert_close(state[row + 1].double().cpu(), last, atol=2e-5, rtol=2e-5)

    channels, width = 256, 4
    x = torch.randn(2, channels, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(channels, width, dtype=torch.bfloat16, device="cuda")
    conv_state = torch.randn(3, channels, width, dtype=torch.bfloat16, device="cuda")
    shifted = torch.cat([conv_state[1:, :, 1:], x.unsqueeze(-1)], dim=-1)
    out = torch.empty_like(x)
    none = torch.empty(0, dtype=torch.int32, device="cuda")
    slots = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    causal_conv1d(x, weight, conv_state, slots, none, is_prefill=False, out=out)
    expected = torch.nn.functional.silu((shifted.double() * weight.double()).sum(-1))
    torch.testing.assert_close(out.double(), expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(conv_state[1:], shifted)


def _real_heads(rows: int, k_dim: int, v_dim: int, dtype: Any, seed: int) -> tuple[Any, Any]:
    """Inputs of ``rows`` tokens with 2 key heads and 6 value heads, and decays."""
    torch.manual_seed(seed)
    q, k = (torch.randn(rows, 2, k_dim, dtype=dtype, device="cuda") for _ in range(2))
    v = torch.randn(rows, 6, v_dim, dtype=dtype, device="cuda")
    beta = torch.sigmoid(torch.randn(rows, 6, device="cuda"))
    return (q, k, v, beta), -torch.rand(rows, 6, device="cuda") * 0.5


def _recurrence(inputs: Any, g: Any, state: Any, *, scale: float, normalize: bool) -> Any:
    """The recurrence in FP64 on the GPU, one token at a time."""
    q, k, v, beta = (t.double() for t in inputs)
    if normalize:
        q, k = (t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6) for t in (q, k))
    q, k = (t.repeat_interleave(v.shape[1] // t.shape[1], dim=1) for t in (q * scale, k))
    state, decay, out = state.double(), torch.exp(g.double()), []
    for t in range(q.shape[0]):
        state = state * decay[t][:, None, None]
        error = v[t] - torch.einsum("hk,hkv->hv", k[t], state)
        state = state + beta[t][:, None, None] * torch.einsum("hk,hv->hkv", k[t], error)
        out.append(torch.einsum("hk,hkv->hv", q[t], state))
    return (torch.stack(out) if out else v), state


def _native(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail where the step would leave the native kernels for the PyTorch code."""
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available():
        pytest.skip("native library unavailable")

    def refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("the PyTorch prefill ran")

    monkeypatch.setattr(linear_attention, "_host_ints", refuse)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("k_dim", "v_dim"), [(32, 32), (64, 64), (128, 128), (256, 256), (128, 40), (64, 200)]
)
def test_native_prefill_of_a_ragged_step(
    monkeypatch: pytest.MonkeyPatch, dtype: Any, k_dim: int, v_dim: int
) -> None:
    _native(monkeypatch)
    offsets, slots = [0, 1, 70, 70, 75, 155], [4, 2, 1, 0, 3]  # one without rows, one of padding
    (q, k, v, beta), g = _real_heads(offsets[-1], k_dim, v_dim, dtype, k_dim + v_dim)
    state = torch.randn(6, 6, k_dim, v_dim, device="cuda") * 0.1
    start = state.clone()
    out = _run((q, k, v, beta), g, state, slots, offsets)
    for index, slot in enumerate(slots):
        rows = slice(offsets[index], offsets[index + 1])
        if slot == 0:
            assert not out[rows].any()
            continue
        inputs = tuple(t[rows] for t in (q, k, v, beta))
        expected, last = _recurrence(
            inputs, g[rows], start[slot], scale=k_dim**-0.5, normalize=True
        )
        torch.testing.assert_close(out[rows].double(), expected, atol=4e-3, rtol=4e-3)
        torch.testing.assert_close(state[slot].double(), last, atol=2e-5, rtol=2e-5)
    assert torch.equal(state[0], start[0])
    assert torch.equal(state[5], start[5])


@pytest.mark.gpu
@pytest.mark.parametrize("case", ["slow decay", "sharp decay", "growth"])
def test_native_prefill_keeps_its_scale_over_many_tokens(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    _native(monkeypatch)
    rows = 2000
    inputs, g = _real_heads(rows, 128, 128, torch.bfloat16, 17)
    if case == "slow decay":
        g = g * 0.002
    elif case == "sharp decay":
        g = torch.where(torch.rand_like(g) < 0.1, g * 400, g)  # down to exp(-200)
    else:
        g = -g * 0.02
    state = torch.randn(2, 6, 128, 128, device="cuda") * 0.1
    expected, last = _recurrence(inputs, g, state[1], scale=128**-0.5, normalize=True)
    out = _run(inputs, g, state, [1], [0, rows])
    size = float(last.abs().max())
    torch.testing.assert_close(out.double(), expected, atol=4e-3 * max(size, 1), rtol=4e-3)
    torch.testing.assert_close(state[1].double(), last, atol=3e-5 * max(size, 1), rtol=3e-5)


@pytest.mark.gpu
def test_native_prefill_does_not_depend_on_how_a_prompt_is_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _native(monkeypatch)
    inputs, g = _real_heads(300, 128, 128, torch.bfloat16, 23)
    whole = torch.randn(2, 6, 128, 128, device="cuda") * 0.1
    parts = whole.clone()
    out = _run(inputs, g, whole, [1], [0, 300])
    cut = [
        _run(tuple(t[a:b] for t in inputs), g[a:b], parts, [1], [0, b - a])
        for a, b in ((0, 7), (7, 8), (8, 133), (133, 300))
    ]
    torch.testing.assert_close(torch.cat(cut).float(), out.float(), atol=4e-3, rtol=8e-3)
    torch.testing.assert_close(parts, whole, atol=2e-5, rtol=2e-5)


@pytest.mark.gpu
def test_native_prefill_without_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    _native(monkeypatch)
    (q, k, v, beta), g = _real_heads(90, 64, 64, torch.bfloat16, 31)
    k = k * 0.1
    state = torch.randn(2, 6, 64, 64, device="cuda") * 0.1
    expected, last = _recurrence((q, k, v, beta), g, state[1], scale=0.25, normalize=False)
    out = torch.empty_like(v)
    gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        state,
        torch.tensor([1], dtype=torch.int64, device="cuda"),
        torch.tensor([0, 90], dtype=torch.int64, device="cuda"),
        is_prefill=True,
        scale=0.25,
        use_qk_l2norm=False,
        out=out,
    )
    torch.testing.assert_close(out.double(), expected, atol=8e-3, rtol=8e-3)
    torch.testing.assert_close(state[1].double(), last, atol=5e-5, rtol=5e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("taps", [2, 3, 4])
@pytest.mark.parametrize("with_bias", [False, True])
def test_native_convolution_of_a_ragged_step(taps: int, with_bias: bool) -> None:
    offsets, slots = [0, 1, 3, 3, 40, 45, 77], [5, 2, 1, 3, 0, 4]
    torch.manual_seed(taps)
    channels = 1030  # not a multiple of what a block or a thread takes
    x = torch.randn(offsets[-1], channels, dtype=torch.bfloat16)
    weight = torch.randn(channels, taps, dtype=torch.bfloat16)
    bias = torch.randn(channels, dtype=torch.bfloat16) if with_bias else None
    start = torch.randn(7, channels, taps, dtype=torch.bfloat16)
    results = []
    for device in ("cpu", "cuda"):
        state, out = start.clone().to(device), torch.empty_like(x, device=device)
        causal_conv1d(
            x.to(device),
            weight.to(device),
            state,
            torch.tensor(slots, dtype=torch.int32, device=device),
            torch.tensor(offsets, dtype=torch.int32, device=device),
            is_prefill=True,
            out=out,
            bias=None if bias is None else bias.to(device),
        )
        results.append((out.float().cpu(), state.cpu()))
    (expected, expected_state), (out, state) = results
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
    assert torch.equal(state, expected_state)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:Synchronization debug mode is a prototype:UserWarning")
def test_native_prefill_never_waits_for_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _native(monkeypatch)
    inputs, g = _real_heads(64, 128, 128, torch.bfloat16, 41)
    state = torch.zeros(2, 6, 128, 128, device="cuda")
    x = torch.randn(64, 256, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(256, 4, dtype=torch.bfloat16, device="cuda")
    conv_state = torch.zeros(2, 256, 4, dtype=torch.bfloat16, device="cuda")
    slots = torch.tensor([1], dtype=torch.int32, device="cuda")
    offsets = torch.tensor([0, 64], dtype=torch.int32, device="cuda")
    q, k, v, beta = inputs
    out, conv_out = torch.empty_like(v), torch.empty_like(x)
    torch.cuda.set_sync_debug_mode("error")
    try:
        causal_conv1d(x, weight, conv_state, slots, offsets, is_prefill=True, out=conv_out)
        gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            state,
            slots,
            offsets,
            is_prefill=True,
            scale=None,
            use_qk_l2norm=True,
            out=out,
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert bool(out.isfinite().all())
    assert bool(conv_out.isfinite().all())
