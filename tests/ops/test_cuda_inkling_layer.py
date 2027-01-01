"""The fused small steps of an Inkling 2 layer against the torch form they replace."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.models import _inkling_layers as layers  # noqa: E402
from ayaka.ops.backends.cuda import kernels  # noqa: E402
from ayaka.ops.relative_attention import WindowSpan  # noqa: E402

pytestmark = pytest.mark.gpu

DEVICE = "cuda"
DTYPES = [torch.bfloat16, torch.float32]


@pytest.fixture(autouse=True)
def _library() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not kernels.has_inkling_layer_ops():
        pytest.skip("the native library is not built, or older than these kernels")
    torch.manual_seed(5)


def _close(got: Any, want: Any, rounded: Any = None) -> None:
    """Equal up to the order of the float32 sums, which may cross one rounding boundary.

    ``rounded`` is the dtype of an intermediate result, if that is coarser than the output.
    """
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    assert torch.isfinite(got).all()
    # One unit in the last place of the output dtype, relative to the largest element of a row.
    unit = 2**-7 if torch.bfloat16 in (want.dtype, rounded) else 2**-19
    scale = want.float().abs().amax(-1, keepdim=True)
    assert ((got.float() - want.float()).abs() <= unit * scale + 1e-12).all()


def _fill(module: Any, scale: float = 1.0) -> None:
    for parameter in module.parameters():
        parameter.copy_(torch.randn_like(parameter.float()) * scale)


def _pair(kind: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
    """The same module with and without the kernels."""
    fused = kind(*args, device=DEVICE, fused=True, **kwargs)
    plain = kind(*args, device=DEVICE, **kwargs)
    _fill(fused, kwargs.pop("scale", 1.0))
    plain.load_state_dict(fused.state_dict())
    return fused, plain


def _run(
    state: Any, slots: list[int], bounds: list[int] | None, capture: Any = None, stash: Any = None
) -> Any:
    """What a convolution reads of an ``InklingRun``."""
    spans, bounds_t = None, None
    ids = torch.tensor(slots, dtype=torch.int64, device=DEVICE)
    if bounds is not None:
        spans = tuple(
            WindowSpan(slot, first, stop - first, 0)
            for slot, first, stop in zip(slots, bounds[:-1], bounds[1:], strict=True)
        )
        bounds_t = torch.tensor(bounds, dtype=torch.int32, device=DEVICE)
    step = SimpleNamespace(
        spans=spans,
        slots=ids,
        row_slots=ids,
        offsets=None,
        capture=capture,
        conv_slots=ids.int(),
        conv_bounds=bounds_t,
    )
    return SimpleNamespace(conv=state, stash=stash, step=step)


def _residual_attention_fp64(query: Any, blocks: list[Any]) -> Any:
    """Exact float64 reference for :func:`residual_attention` on the given input tensors."""
    stacked = torch.stack([b.double() for b in blocks], dim=1)
    rms = torch.rsqrt(stacked.square().mean(-1, keepdim=True) + layers._RESIDUAL_EPS)
    states = stacked * rms
    logits = torch.matmul(states, query.double().t()) * (query.shape[-1] ** -0.5)
    weights = torch.softmax(logits, dim=1)
    return torch.matmul(weights.transpose(1, 2), states)


def _message_gate_fp64(module: Any, x: Any, message: Any) -> Any:
    """Exact float64 reference for :class:`MessageGate` on float32 inputs/weights."""
    x64 = x.double()
    m64 = message.double()
    nx = x64 * torch.rsqrt(x64.square().mean(-1, keepdim=True) + module.eps)
    nm = m64 * torch.rsqrt(m64.square().mean(-1, keepdim=True) + module.eps)
    both = torch.cat((nx, nm), dim=-1)
    low = torch.nn.functional.linear(both, module.down_weight.double())
    forget = torch.tanh(torch.nn.functional.linear(low, module.forget_weight.double()))
    gain = torch.tanh(torch.nn.functional.linear(low, module.gain_weight.double()))
    return (1.0 - forget) * x64 + gain * m64


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("queries", [1, 3, 4])
@pytest.mark.parametrize(("rows", "count", "hidden"), [(1, 1, 64), (5, 3, 200), (70, 5, 2304)])
def test_residual_attention(dtype: Any, queries: int, rows: int, count: int, hidden: int) -> None:
    query = torch.randn(queries, hidden, device=DEVICE) * 3
    blocks = [torch.randn(rows, hidden, device=DEVICE, dtype=dtype) * 4**i for i in range(count)]
    blocks[-1] = blocks[-1].float()  # the partial block of the expert input is not rounded
    got = layers.residual_attention(query, blocks, fused=True)
    plain = layers.residual_attention(query, blocks)
    ref64 = _residual_attention_fp64(query, blocks)
    # Compare against the exact FP64 reference so GPU-architecture-dependent cuBLAS reduction
    # order in torch.matmul does not cause spurious failures when the fused kernel is closer.
    _close(got, ref64.float())
    err_fused = (got.double() - ref64).abs()
    err_plain = (plain.double() - ref64).abs()
    scale = ref64.abs().amax(-1, keepdim=True)
    assert (err_fused <= err_plain.amax() + 2**-19 * scale + 1e-12).all()


def test_residual_attention_beyond_the_block_limit_takes_the_torch_form() -> None:
    query = torch.randn(1, 64, device=DEVICE)
    blocks = [torch.randn(2, 64, device=DEVICE) for _ in range(kernels.INKLING_MAX_BLOCKS + 1)]
    got = layers.residual_attention(query, blocks, fused=True)
    torch.testing.assert_close(got, layers.residual_attention(query, blocks), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("rows", "width"), [(1, 1), (3, 255), (70, 2304)])
def test_rms_scale(dtype: Any, rows: int, width: int) -> None:
    fused, plain = _pair(layers.RMSScale, width, 1e-6, dtype=dtype)
    for x in (
        torch.randn(rows, width, device=DEVICE) * 50,
        torch.zeros(rows, width, device=DEVICE),
    ):
        _close(fused(x), plain(x))
        _close(fused(x.to(dtype)), plain(x.to(dtype)))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("rows", "hidden", "rank"), [(1, 40, 3), (17, 256, 8), (70, 2304, 64)])
def test_message_gate(dtype: Any, rows: int, hidden: int, rank: int) -> None:
    fused, plain = _pair(layers.MessageGate, hidden, rank, 1e-6, dtype=dtype)
    for module in (fused, plain):
        module.down_weight.mul_(rank**-0.5 * 0.1)
    x, message = (torch.randn(2, rows, hidden, device=DEVICE) * 3).unbind()

    pair = [layers.rms_normalize(value, 1e-6) for value in (x, message)]
    both = kernels.inkling_rms_norm(x, message, eps=1e-6, dtype=dtype)
    _close(both, torch.cat(pair, dim=-1).to(dtype))
    # From the same low-rank vector the merge agrees in float32, whatever dtype that vector has.
    low = torch.nn.functional.linear(both, plain.down_weight)
    forget, gain = (
        torch.tanh(torch.nn.functional.linear(low.float(), weight.float()))
        for weight in (plain.forget_weight, plain.gain_weight)
    )
    merged = kernels.inkling_gate_merge(low, plain.forget_weight, plain.gain_weight, x, message)
    _close(merged, (1 - forget) * x + gain * message)
    got_full = fused(x, message)
    plain_full = plain(x, message)
    if dtype == torch.float32:
        ref64 = _message_gate_fp64(plain, x, message)
        err_fused = (got_full.double() - ref64).abs().amax().item()
        err_plain = (plain_full.double() - ref64).abs().amax().item()
        scale = ref64.abs().amax().item()
        assert torch.isfinite(got_full).all()
        assert err_fused <= max(err_plain * 2.0, 2**-19 * scale) + 1e-6
    else:
        _close(got_full, plain_full, rounded=dtype)
    # Rows that are a view into a wider tensor, as the torch form of residual attention gives them.
    views = [torch.stack((value, value), dim=1)[:, 0] for value in (x, message)]
    assert rows == 1 or not views[0].is_contiguous()
    torch.testing.assert_close(fused(*views), fused(x, message), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("heads", [None, 4])
@pytest.mark.parametrize("taps", [2, 3, 4, 5])
def test_short_conv_and_its_state(dtype: Any, heads: int | None, taps: int) -> None:
    width, hidden, first = 520, 48, 8
    fused, plain = _pair(
        layers.ShortConv, width, taps, first, dynamic_heads=heads, input_size=hidden, dtype=dtype
    )
    states = [torch.randn(6, width + 20, taps - 1, device=DEVICE, dtype=dtype)] * 2
    states[1] = states[0].clone()
    # Prefill of three requests, one without rows and one shorter than the taps; then decode.
    for slots, bounds in (([4, 2, 5], [0, 33, 33, 34]), ([2, 5, 4], None)):
        rows = len(slots) if bounds is None else bounds[-1]
        x = torch.randn(rows, width, device=DEVICE, dtype=dtype)
        h = torch.randn(rows, hidden, device=DEVICE, dtype=dtype) * 0.1
        got, tail = fused(x, _run(states[0], slots, bounds), h)
        want, _ = plain(x, _run(states[1], slots, bounds), h)
        assert tail is None
        _close(got, want)
        assert torch.equal(states[0], states[1])


def test_short_conv_leaves_a_checkpoint_to_the_torch_form() -> None:
    fused, _ = _pair(layers.ShortConv, 16, 4, 0, dtype=torch.float32)
    state = torch.zeros(2, 16, 3, device=DEVICE)
    _, tail = fused(torch.ones(5, 16, device=DEVICE), _run(state, [1], [0, 5], capture=object()))
    assert tail is not None
    assert tail.padded[0].shape == (16, 3 + 5)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [16, 100, 128])
def test_head_vectors(dtype: Any, dim: int) -> None:
    rows, heads = 9, 6
    x = torch.randn(rows, heads, dim, device=DEVICE, dtype=dtype)
    x[::2] *= 30  # clipped, and in the rows between not
    gain = torch.rand(heads, dim, device=DEVICE, dtype=dtype) + 0.5
    positions = torch.tensor([0, 1, 14, 15, 16, 17, 900, 8191, 10**6], device=DEVICE)
    limit, floor, alpha = 22.6, 16.0, 0.1

    clipped = layers._clip(x.float() * gain.float(), limit).to(dtype)
    _close(kernels.inkling_head_vectors(x, gain=gain, clip=limit), clipped)
    growth = 1.0 + alpha * torch.log(((positions + 1).float() / floor).clamp(min=1.0))
    grown = (clipped.float() * growth[:, None, None]).to(dtype)
    got = kernels.inkling_head_vectors(
        x, gain=gain, clip=limit, positions=positions, growth=(floor, alpha)
    )
    _close(got, grown)
    _close(kernels.inkling_head_vectors(x, eps=1e-6), layers.rms_normalize(x, 1e-6).to(dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_sigmoid_product(dtype: Any) -> None:
    a, b = torch.randn(2, 7, 3072, device=DEVICE, dtype=dtype).unbind()
    b = b * 20
    got = kernels.inkling_sigmoid_product(a, b)
    _close(got, (a.float() * torch.sigmoid(b.float())).to(dtype))


def test_layer_steps_replay_in_a_cuda_graph() -> None:
    """New inputs and slots at the same addresses, with a state that moves from replay to replay."""
    rows, width, dtype = 3, 512, torch.bfloat16
    norm, plain_norm = _pair(layers.RMSScale, width, 1e-6, dtype=dtype)
    conv, plain_conv = _pair(layers.ShortConv, width, 4, 0, dtype=dtype)
    query = torch.randn(1, width, device=DEVICE)
    x = torch.zeros(rows, width, device=DEVICE, dtype=dtype)
    out = torch.zeros_like(x)
    states = [torch.zeros(8, width, 3, device=DEVICE, dtype=dtype) for _ in range(2)]
    run = _run(states[0], [1, 2, 3], None)

    def step(norm: Any, conv: Any, run: Any, fused: bool) -> Any:
        mixed = layers.residual_attention(query, (x, norm(x)), fused=fused)[:, 0]
        return conv(norm(mixed), run)[0]

    step(norm, conv, run, fused=True)
    states[0].zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.copy_(step(norm, conv, run, fused=True))
    for slots in ([1, 2, 3], [3, 1, 2], [7, 6, 1]):
        x.copy_(torch.randn_like(x))
        run.step.conv_slots.copy_(torch.tensor(slots, device=DEVICE))
        graph.replay()
        want = step(plain_norm, plain_conv, _run(states[1], slots, None), fused=False)
        _close(out, want)
    _close(states[0].flatten(1), states[1].flatten(1))


def test_a_wrong_tensor_is_refused() -> None:
    from ayaka.core.errors import BackendError

    x = torch.randn(4, 8, device=DEVICE)
    with pytest.raises(BackendError, match="contiguous"):
        kernels.inkling_rms_norm(x[:, ::2], eps=1e-6, dtype=torch.float32)
    with pytest.raises(BackendError, match="gain"):
        kernels.inkling_rms_norm(x, gain=torch.ones(9, device=DEVICE), eps=1e-6, dtype=x.dtype)
    with pytest.raises(BackendError, match="6 taps"):
        kernels.inkling_short_conv(
            x, x, None, x, x, None, first_channel=0, heads=1, num_taps=6, factor=1.0
        )
