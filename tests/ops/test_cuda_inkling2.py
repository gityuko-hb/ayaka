"""GPU parity and CUDA-Graph tests for Inkling 2 native CUDA MoE and RelativeAttention kernels."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import ForwardMode, KVLayoutKind  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.cuda import kernels as cuda_kernels  # noqa: E402
from ayaka.ops.backends.torch import relative_attention as torch_rel  # noqa: E402
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers  # noqa: E402
from ayaka.ops.relative_attention import WindowSpan  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.weights.modelopt import (  # noqa: E402
    MXFP8,
    NVFP4,
    dequantize_modelopt_nvfp4,
    dequantize_mxfp8,
)

pytestmark = pytest.mark.gpu


def _require_cuda_dll() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not cuda_kernels.is_available():
        pytest.skip("ayaka_cuda_kernels library not built")
    if not cuda_kernels.has_inkling_moe() or not cuda_kernels.has_relative_attention():
        pytest.skip("Inkling 2 CUDA kernels not present in loaded library")


def _reference_inkling_swiglu(hidden: Any, gate_cap: float, up_cap: float) -> Any:
    gate, up = hidden[..., ::2].float(), hidden[..., 1::2].float()
    capped = torch.tanh(gate / gate_cap) * gate_cap
    up_c = torch.tanh(up / up_cap) * up_cap
    return (capped * torch.sigmoid(gate) * up_c).to(hidden.dtype)


def _reference_moe(
    x: Any,
    gu_dense: Any,
    dn_dense: Any,
    ids: Any,
    weights: Any,
    *,
    gate_cap: float,
    up_cap: float,
) -> Any:
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    num_tokens, top_k = ids.shape
    for tok in range(num_tokens):
        for j in range(top_k):
            e = int(ids[tok, j].item())
            h = torch.nn.functional.linear(x[tok : tok + 1], gu_dense[e])
            a = _reference_inkling_swiglu(h, gate_cap, up_cap)
            y = torch.nn.functional.linear(a, dn_dense[e])
            out[tok] += y[0].float() * float(weights[tok, j].item())
    return out.to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dims", [(32, 32, 4, 2, 3), (256, 512, 8, 4, 5)])
def test_nvfp4_inkling_moe_matches_reference(
    dtype: Any, dims: tuple[int, int, int, int, int]
) -> None:
    _require_cuda_dll()
    hidden, inner, num_experts, top_k, num_tokens = dims
    torch.manual_seed(42)
    device = torch.device("cuda")

    x = torch.randn(num_tokens, hidden, dtype=dtype, device=device) * 0.5
    gu_blocks = torch.randint(
        0, 256, (num_experts, 2 * inner, hidden // 2), dtype=torch.uint8, device=device
    )
    gu_scales = (
        torch.rand(num_experts, 2 * inner, hidden // 16, dtype=torch.float32, device=device) * 3.0
        + 0.25
    ).to(torch.float8_e4m3fn)
    gu_amax = torch.rand(num_experts, dtype=torch.float32, device=device) * 2.0 + 0.5
    gu_denom = torch.tensor([448.0 * 6.0], dtype=torch.float32, device=device)

    dn_blocks = torch.randint(
        0, 256, (num_experts, hidden, inner // 2), dtype=torch.uint8, device=device
    )
    dn_scales = (
        torch.rand(num_experts, hidden, inner // 16, dtype=torch.float32, device=device) * 3.0
        + 0.25
    ).to(torch.float8_e4m3fn)
    dn_amax = torch.rand(num_experts, dtype=torch.float32, device=device) * 2.0 + 0.5
    dn_denom = torch.tensor([448.0 * 6.0], dtype=torch.float32, device=device)

    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.softmax(
        torch.randn(num_tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )

    got = cuda_kernels.nvfp4_inkling_moe(
        x,
        gu_blocks,
        gu_scales,
        gu_amax,
        gu_denom,
        dn_blocks,
        dn_scales,
        dn_amax,
        dn_denom,
        ids,
        weights,
        gate_cap=4.0,
        up_cap=25.0,
    )
    gu_dense = dequantize_modelopt_nvfp4(gu_blocks, gu_scales, gu_amax / gu_denom[0], dtype=dtype)
    dn_dense = dequantize_modelopt_nvfp4(dn_blocks, dn_scales, dn_amax / dn_denom[0], dtype=dtype)
    want = _reference_moe(x, gu_dense, dn_dense, ids, weights, gate_cap=4.0, up_cap=25.0)

    atol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    rtol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dims", [(32, 32, 4, 2, 3), (256, 512, 8, 4, 5)])
def test_mxfp8_inkling_moe_matches_reference(
    dtype: Any, dims: tuple[int, int, int, int, int]
) -> None:
    _require_cuda_dll()
    hidden, inner, num_experts, top_k, num_tokens = dims
    torch.manual_seed(99)
    device = torch.device("cuda")

    x = torch.randn(num_tokens, hidden, dtype=dtype, device=device) * 0.5
    gu_w = (
        torch.randn(num_experts, 2 * inner, hidden, dtype=torch.float32, device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    gu_s = torch.randint(
        120, 125, (num_experts, 2 * inner, hidden // 32), dtype=torch.uint8, device=device
    )
    dn_w = (torch.randn(num_experts, hidden, inner, dtype=torch.float32, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    dn_s = torch.randint(
        120, 125, (num_experts, hidden, inner // 32), dtype=torch.uint8, device=device
    )

    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.softmax(
        torch.randn(num_tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )

    got = cuda_kernels.mxfp8_inkling_moe(
        x, gu_w, gu_s, dn_w, dn_s, ids, weights, gate_cap=4.0, up_cap=25.0
    )
    gu_dense = dequantize_mxfp8(gu_w, gu_s, dtype=dtype)
    dn_dense = dequantize_mxfp8(dn_w, dn_s, dtype=dtype)
    want = _reference_moe(x, gu_dense, dn_dense, ids, weights, gate_cap=4.0, up_cap=25.0)

    atol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    rtol = 2e-2 if dtype is torch.bfloat16 else 1e-4
    torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
def test_inkling_moe_cuda_graph_capture_exact(fmt: Any) -> None:
    _require_cuda_dll()
    device = torch.device("cuda")
    hidden, inner, num_experts, top_k, num_tokens = 128, 256, 8, 4, 2
    torch.manual_seed(7)

    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.softmax(
        torch.randn(num_tokens, top_k, dtype=torch.float32, device=device), dim=-1
    )
    out = torch.empty_like(x)

    if fmt == NVFP4:
        gu_b = torch.randint(
            0, 256, (num_experts, 2 * inner, hidden // 2), dtype=torch.uint8, device=device
        )
        gu_s = (torch.rand(num_experts, 2 * inner, hidden // 16, device=device) + 0.5).to(
            torch.float8_e4m3fn
        )
        gu_a = torch.ones(num_experts, dtype=torch.float32, device=device)
        gu_d = torch.tensor([16.0], dtype=torch.float32, device=device)
        dn_b = torch.randint(
            0, 256, (num_experts, hidden, inner // 2), dtype=torch.uint8, device=device
        )
        dn_s = (torch.rand(num_experts, hidden, inner // 16, device=device) + 0.5).to(
            torch.float8_e4m3fn
        )
        dn_a = torch.ones(num_experts, dtype=torch.float32, device=device)
        dn_d = torch.tensor([16.0], dtype=torch.float32, device=device)

        def run() -> None:
            cuda_kernels.nvfp4_inkling_moe(
                x,
                gu_b,
                gu_s,
                gu_a,
                gu_d,
                dn_b,
                dn_s,
                dn_a,
                dn_d,
                ids,
                weights,
                gate_cap=4.0,
                up_cap=25.0,
                out=out,
            )
    else:
        gu_w = torch.randn(num_experts, 2 * inner, hidden, device=device).to(torch.float8_e4m3fn)
        gu_s = torch.randint(
            124, 128, (num_experts, 2 * inner, hidden // 32), dtype=torch.uint8, device=device
        )
        dn_w = torch.randn(num_experts, hidden, inner, device=device).to(torch.float8_e4m3fn)
        dn_s = torch.randint(
            124, 128, (num_experts, hidden, inner // 32), dtype=torch.uint8, device=device
        )

        def run() -> None:
            cuda_kernels.mxfp8_inkling_moe(
                x, gu_w, gu_s, dn_w, dn_s, ids, weights, gate_cap=4.0, up_cap=25.0, out=out
            )

    run()
    eager = out.clone()
    out.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, eager, atol=0.0, rtol=0.0)


def _packed(fmt: Any, experts: int, rows: int, cols: int, *, seed: int) -> tuple[Any, ...]:
    """Random packed weights of one projection, as the kernels take them."""
    device = torch.device("cuda")
    gen = torch.Generator(device).manual_seed(seed)
    if fmt == NVFP4:
        scales = torch.rand(experts, rows, cols // 16, device=device, generator=gen) * 3.0 + 0.25
        return (
            torch.randint(
                0, 256, (experts, rows, cols // 2), dtype=torch.uint8, device=device, generator=gen
            ),
            scales.to(torch.float8_e4m3fn),
            torch.rand(experts, device=device, generator=gen) * 2.0 + 0.5,
            torch.tensor([448.0 * 6.0], device=device),
        )
    weights = torch.randn(experts, rows, cols, device=device, generator=gen) * 0.5
    return (
        weights.to(torch.float8_e4m3fn),
        torch.randint(
            120, 125, (experts, rows, cols // 32), dtype=torch.uint8, device=device, generator=gen
        ),
    )


def _run_moe(fmt: Any, *args: Any, **kwargs: Any) -> Any:
    run = cuda_kernels.nvfp4_inkling_moe if fmt == NVFP4 else cuda_kernels.mxfp8_inkling_moe
    return run(*args, gate_cap=4.0, up_cap=25.0, **kwargs)


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    ("experts", "top_k", "tokens"),
    [
        (1, 1, 33),  # one paged expert: items of 16, 16 and 1 routes, no sort
        (8, 4, 65),
        (24, 8, 300),  # more than one launch of 256 tokens
        (128, 8, 40),  # most items are shorter than 16 routes
    ],
)
def test_grouped_inkling_moe_matches_the_per_route_kernel(
    monkeypatch: pytest.MonkeyPatch, fmt: Any, experts: int, top_k: int, tokens: int
) -> None:
    _require_cuda_dll()
    device = torch.device("cuda")
    hidden, inner = 384, 256  # 384 rows of `down` end in the middle of a stage of tiles
    torch.manual_seed(5)
    gate_up = _packed(fmt, experts, 2 * inner, hidden, seed=1)
    down = _packed(fmt, experts, hidden, inner, seed=2)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)]).int()
    weights = torch.softmax(torch.randn(tokens, top_k, device=device), dim=-1)
    calls: list[str] = []
    grouped = cuda_kernels._inkling_moe_grouped

    def spy(entry: str, *args: Any, **kwargs: Any) -> None:
        calls.append(entry)
        grouped(entry, *args, **kwargs)

    monkeypatch.setattr(cuda_kernels, "_inkling_moe_grouped", spy)
    got = _run_moe(fmt, x, *gate_up, *down, ids, weights)
    again = _run_moe(fmt, x, *gate_up, *down, ids, weights)
    assert len(calls) == 2
    monkeypatch.setattr(cuda_kernels, "_INKLING_GROUPED_ROUTES", 1 << 30)
    want = _run_moe(fmt, x, *gate_up, *down, ids, weights)

    assert len(calls) == 2  # the reference really is the per-route kernel
    assert torch.equal(got, again)
    assert float(want.float().abs().max()) > 0
    error = (got.float() - want.float()).norm() / want.float().norm()
    assert float(error) < 2e-3


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize("batch", [1, 5, 24])
@pytest.mark.parametrize("tokens", [1, 4, 65])
def test_experts_in_slots_give_what_stacked_experts_give(
    monkeypatch: pytest.MonkeyPatch, fmt: Any, batch: int, tokens: int
) -> None:
    """Bit for bit, in one launch or in many, with slots that are used again by the next batch."""
    _require_cuda_dll()
    device = torch.device("cuda")
    hidden, inner, experts, top_k = 384, 256, 24, 8
    torch.manual_seed(5)
    gate_up = _packed(fmt, experts, 2 * inner, hidden, seed=1)
    down = _packed(fmt, experts, hidden, inner, seed=2)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device) * 0.5
    if not cuda_kernels.inkling_slots_fit(x, inner):
        pytest.skip("the native library predates the slot kernels")
    ids = torch.stack([torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)])
    weights = torch.softmax(torch.randn(tokens, top_k, device=device), dim=-1)
    monkeypatch.setattr(cuda_kernels, "_inkling_grouped_fits", lambda *_: True)
    want = _run_moe(fmt, x, *gate_up, *down, ids.int(), weights)

    pieces = (*gate_up[:2], *down[:2])
    slots = [
        torch.empty((batch, *piece.shape[1:]), dtype=torch.uint8, device=device)
        for piece in (p.view(torch.uint8) for p in pieces)
    ]
    routes = ids.reshape(-1).cpu()
    needed = torch.randperm(experts).tolist()
    needed = [expert for expert in needed if expert in routes]
    groups = [needed[at : at + batch] for at in range(0, len(needed), batch)]
    filled: list[int] = []

    def fill(index: int) -> None:
        filled.append(index)
        for slot, expert in enumerate(groups[index]):
            for target, piece in zip(slots, pieces, strict=True):
                target[slot].copy_(piece[expert].view(torch.uint8))

    got = cuda_kernels.inkling_moe_slots(
        x,
        routes,
        weights,
        [
            {expert: [t[slot].data_ptr() for t in slots] for slot, expert in enumerate(group)}
            for group in groups
        ],
        (*gate_up[2:], *down[2:]),
        inner=inner,
        gate_cap=4.0,
        up_cap=25.0,
        fill=fill,
    )
    assert filled == list(range(len(groups)))
    assert torch.equal(got, want)


def test_inkling_moe_items_cover_every_route_once() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    ids = torch.tensor([3] * 35 + [0] * 16 + [7] + [2] * 17, dtype=torch.int32, device="cuda")
    ids = ids[torch.randperm(len(ids), device="cuda")]
    experts, order, items = cuda_kernels._inkling_moe_items(ids, 8)

    starts = items.tolist()
    assert sorted(order.tolist()) == list(range(len(ids)))
    assert torch.equal(ids[order.long()], experts)
    assert starts == sorted(starts)
    assert starts[0] == 0
    assert starts[-1] == len(ids)
    spans = [(a, b) for a, b in itertools.pairwise(starts) if a < b]
    assert all(b - a <= 16 and len(set(experts[a:b].tolist())) == 1 for a, b in spans)
    assert len(spans) == 3 + 1 + 1 + 2


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8], ids=["nvfp4", "mxfp8"])
def test_grouped_inkling_moe_replays_in_a_cuda_graph(fmt: Any) -> None:
    """The items change between replays, so nothing about them may be fixed at capture."""
    _require_cuda_dll()
    device = torch.device("cuda")
    hidden, inner, experts, top_k, tokens = 128, 256, 8, 4, 48
    gate_up = _packed(fmt, experts, 2 * inner, hidden, seed=1)
    down = _packed(fmt, experts, hidden, inner, seed=2)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
    ids = torch.zeros((tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.full((tokens, top_k), 0.25, device=device)
    out = torch.empty_like(x)
    _run_moe(fmt, x, *gate_up, *down, ids, weights, out=out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run_moe(fmt, x, *gate_up, *down, ids, weights, out=out)
    for seed in (1, 2):
        torch.manual_seed(seed)
        ids.copy_(torch.randint(0, experts, ids.shape, device=device))
        graph.replay()
        replayed = out.clone()
        assert torch.equal(replayed, _run_moe(fmt, x, *gate_up, *down, ids, weights))


@pytest.mark.parametrize("dtype", [DType.FP32, DType.BF16])
@pytest.mark.parametrize("head_dim", [8, 64, 128])
def test_cuda_relative_attention_window_decode_matches_torch(dtype: DType, head_dim: int) -> None:
    _require_cuda_dll()
    device = torch.device("cuda")
    tdtype = dtype.torch_dtype
    batch, heads, kv_heads, window, d_rel = 3, 8, 2, 16, 4
    scale = head_dim**-0.5
    torch.manual_seed(123)

    ops_cuda = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=True)
    assert ops_cuda.providers["relative_attention"] == "cuda"

    ring_cuda = torch.full(
        (5, 2 * kv_heads, window, head_dim), float("nan"), dtype=tdtype, device=device
    )
    ring_cuda[1:4].normal_()
    ring_ref = ring_cuda.clone()

    q = torch.randn(batch, heads, head_dim, dtype=tdtype, device=device)
    kv = torch.randn(batch, 2 * kv_heads, head_dim, dtype=tdtype, device=device)
    rel_states = torch.randn(batch, heads, d_rel, dtype=tdtype, device=device)
    rel_profile = torch.randn(d_rel, window, dtype=tdtype, device=device)
    sinks = torch.randn(batch, heads, dtype=torch.float32, device=device)
    slots = torch.tensor([1, 2, 3], dtype=torch.int32, device=device)
    # Test boundary: pos=0 (only 1 valid entry, rest NaN), pos=5 (< window), pos=25 (wrapped)
    positions = torch.tensor([0, 5, 25], dtype=torch.int32, device=device)
    ring_cuda[1, :, 1:].fill_(float("nan"))
    ring_ref[1, :, 1:].fill_(float("nan"))

    out_cuda = torch.empty_like(q)
    out_ref = torch.empty_like(q)
    ops_cuda.relative_attention.attend_window(
        q,
        kv,
        rel_states,
        rel_profile,
        sinks,
        ring_cuda,
        out_cuda,
        scale=scale,
        slots=slots,
        positions=positions,
        spans=None,
    )
    torch_rel.attend_window(
        q,
        kv,
        rel_states,
        rel_profile,
        sinks,
        ring_ref,
        out_ref,
        scale=scale,
        slots=slots,
        positions=positions,
        spans=None,
    )
    atol = 1e-2 if dtype is DType.BF16 else 1e-5
    rtol = 1e-2 if dtype is DType.BF16 else 1e-5
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(ring_cuda[1:4, :, 0], ring_ref[1:4, :, 0])


@pytest.mark.parametrize("dtype", [DType.BF16, DType.FP32])
@pytest.mark.parametrize("head_dim", [64, 66])
def test_cuda_ring_with_spare_entries_matches_torch(dtype: DType, head_dim: int) -> None:
    """Draft windows of two requests in one step, over rings that hold refused rows (NaN here)."""
    _require_cuda_dll()
    if not hasattr(cuda_kernels._require_lib(), "ayaka_rel_attn_ring_decode"):
        pytest.skip("the native library predates the ring kernel")
    tdtype, window, spare, heads, kv_heads, d_rel = dtype.torch_dtype, 16, 3, 8, 2, 4
    entries = window + spare
    torch.manual_seed(7)

    def normal(*shape: int, of: Any = tdtype) -> Any:
        return torch.randn(shape, dtype=of, device="cuda")

    ring = torch.zeros((3, 2 * kv_heads, entries, head_dim), dtype=tdtype, device="cuda")
    ring[1:].normal_()
    starts, rows = (40, 5), (4, 2)  # one ring has wrapped, the other is not full yet
    for slot, start, count in zip((1, 2), starts, rows, strict=True):
        # What this step does not write and no row may see: the refused rows of the step before.
        for position in range(start + count, start + 1 + spare):
            ring[slot, :, position % entries] = float("nan")
    reference = ring.clone()
    total = sum(rows)
    slots = torch.tensor([1] * 4 + [2] * 2, dtype=torch.int32, device="cuda")
    positions = torch.tensor([40, 41, 42, 43, 5, 6], dtype=torch.int32, device="cuda")
    q, kv = normal(total, heads, head_dim), normal(total, 2 * kv_heads, head_dim)
    rel, profile = normal(total, heads, d_rel), normal(d_rel, window)
    sinks = normal(total, heads, of=torch.float32)

    def run(ops: Any, into: Any) -> Any:
        out = torch.empty_like(q)
        ops.attend_window(
            q,
            kv,
            rel,
            profile,
            sinks,
            into,
            out,
            scale=head_dim**-0.5,
            slots=slots,
            positions=positions,
            spans=None,
        )
        return out

    ops = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=True)
    tolerance = 1e-2 if dtype is DType.BF16 else 1e-5
    got, want = run(ops.relative_attention, ring), run(torch_rel, reference)
    assert bool(want.isfinite().all())
    torch.testing.assert_close(got, want, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(ring, reference, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [DType.BF16, DType.FP32])
@pytest.mark.parametrize(("head_dim", "window"), [(6, 16), (128, 16), (256, 40)])
def test_cuda_window_prefill_matches_torch(dtype: DType, head_dim: int, window: int) -> None:
    """Chunks of several requests in one step, shorter and longer than the ring, twice in a row."""
    _require_cuda_dll()
    if not cuda_kernels.has_relative_window_prefill():
        pytest.skip("the native library predates the prefill kernel")
    tdtype, heads, kv_heads, d_rel, spare = dtype.torch_dtype, 6, 2, 4, 3
    torch.manual_seed(11)

    def normal(*shape: int, of: Any = tdtype) -> Any:
        return torch.randn(shape, dtype=of, device="cuda")

    ops = load_backend(["cuda", "torch"], device="cuda", dtype=dtype)
    # Entries no token has written are NaN: reading one would show.
    ring = torch.full(
        (5, 2 * kv_heads, window + spare, head_dim), float("nan"), dtype=tdtype, device="cuda"
    )
    reference = ring.clone()
    starts = {3: 0, 1: 0, 4: 0}
    for counts in ((1, 7, 50), (30, 0, 1), (5, 64, 200)):
        spans, first = [], 0
        for (slot, start), count in zip(starts.items(), counts, strict=True):
            spans.append(WindowSpan(slot, first, count, start))
            first += count
        q, kv = normal(first, heads, head_dim), normal(first, 2 * kv_heads, head_dim)
        rel, profile = normal(first, heads, d_rel), normal(d_rel, window)
        sinks = normal(first, heads)
        slots = torch.tensor(list(starts), device="cuda")
        positions = torch.cat(
            [torch.arange(span.start, span.start + span.rows, device="cuda") for span in spans]
        )
        outs = []
        for backend, into in ((ops.relative_attention, ring), (torch_rel, reference)):
            out = torch.empty_like(q)
            backend.attend_window(
                q,
                kv,
                rel,
                profile,
                sinks,
                into,
                out,
                scale=head_dim**-0.5,
                slots=slots,
                positions=positions,
                spans=tuple(spans),
            )
            outs.append(out)
        tolerance = 1e-2 if dtype is DType.BF16 else 1e-5
        assert bool(outs[1].isfinite().all())
        torch.testing.assert_close(*outs, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(ring, reference, atol=0, rtol=0, equal_nan=True)
        starts = {span.slot: span.start + span.rows for span in spans}


@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("codec", [RAW_CODEC, FP8_E4M3_CODEC])
@pytest.mark.parametrize("dtype", [DType.FP32, DType.BF16])
def test_cuda_relative_attention_paged_decode_matches_torch_and_graph(
    layout: KVLayoutKind, codec: str, dtype: DType
) -> None:
    _require_cuda_dll()
    device = torch.device("cuda")
    tdtype = dtype.torch_dtype
    batch, heads, kv_heads, head_dim, block_size, d_rel, extent = 3, 8, 2, 64, 4, 4, 6
    scale = head_dim**-0.5
    torch.manual_seed(456)

    ops_cuda = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=True)
    assert ops_cuda.providers["relative_attention"] == "cuda"

    num_blocks = 32
    shape = (
        (num_blocks, block_size, kv_heads, head_dim)
        if layout is KVLayoutKind.NHD
        else (num_blocks, kv_heads, block_size, head_dim)
    )
    if codec == FP8_E4M3_CODEC:
        k_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        v_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        buffers = KVBuffers(k_buf, v_buf, layout, FP8_E4M3_CODEC, k_scale=0.25, v_scale=0.5)
    else:
        k_buf = torch.randn(shape, dtype=tdtype, device=device)
        v_buf = torch.randn(shape, dtype=tdtype, device=device)
        buffers = KVBuffers(k_buf, v_buf, layout, RAW_CODEC)

    block_table = torch.tensor(
        [
            [1, 2, 3, 4, 5, 6, 0, 0],
            [7, 8, 9, 10, 0, 0, 0, 0],
            [11, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
        device=device,
    )
    # Include length > extent (22), length == extent (6), and length == 1 (1)
    kv_lengths = torch.tensor([22, 6, 1], dtype=torch.int32, device=device)
    meta = ops_cuda.attention.plan(
        ForwardMode.DECODE,
        torch.ones(batch, dtype=torch.int32, device=device),
        kv_lengths,
        block_table,
        block_size,
    )

    q = torch.randn(batch, heads, head_dim, dtype=tdtype, device=device)
    rel_states = torch.randn(batch, heads, d_rel, dtype=tdtype, device=device)
    rel_profile = torch.randn(d_rel, extent, dtype=tdtype, device=device)
    sinks = torch.randn(batch, heads, dtype=torch.float32, device=device)

    out_cuda = torch.empty_like(q)
    out_ref = torch.empty_like(q)
    ops_cuda.relative_attention.attend_paged(
        q, rel_states, rel_profile, sinks, buffers, meta, out_cuda, scale=scale
    )
    torch_rel.attend_paged(q, rel_states, rel_profile, sinks, buffers, meta, out_ref, scale=scale)
    atol = 1e-2 if dtype is DType.BF16 else 1e-5
    rtol = 1e-2 if dtype is DType.BF16 else 1e-5
    torch.testing.assert_close(out_cuda, out_ref, atol=atol, rtol=rtol)

    # Verify CUDA Graph capture replays bit-identically
    out_graph = torch.zeros_like(q)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops_cuda.relative_attention.attend_paged(
            q, rel_states, rel_profile, sinks, buffers, meta, out_graph, scale=scale
        )
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph, out_cuda, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("max_blocks", [4, 32])
@pytest.mark.parametrize("codec", [RAW_CODEC, FP8_E4M3_CODEC])
def test_cuda_relative_attention_paged_decode_vec4_split_and_single_stage(
    max_blocks: int, codec: str
) -> None:
    """Exercise single-stage (max_blocks<8) and Split-KV with empty tail splits (VEC4 D=128)."""
    _require_cuda_dll()
    device = torch.device("cuda")
    dtype = DType.BF16
    tdtype = dtype.torch_dtype
    batch, heads, kv_heads, head_dim, block_size, d_rel, extent = 3, 16, 4, 128, 16, 16, 128
    scale = head_dim**-0.5
    torch.manual_seed(789)

    ops_cuda = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=True)
    num_blocks = max_blocks * batch + 4
    shape = (num_blocks, block_size, kv_heads, head_dim)
    if codec == FP8_E4M3_CODEC:
        k_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        v_buf = (torch.randn(shape, device=device) * 2.0).to(torch.float8_e4m3fn)
        buffers = KVBuffers(
            k_buf, v_buf, KVLayoutKind.NHD, FP8_E4M3_CODEC, k_scale=0.25, v_scale=0.5
        )
    else:
        k_buf = torch.randn(shape, dtype=tdtype, device=device)
        v_buf = torch.randn(shape, dtype=tdtype, device=device)
        buffers = KVBuffers(k_buf, v_buf, KVLayoutKind.NHD, RAW_CODEC)

    block_table = torch.arange(1, 1 + batch * max_blocks, dtype=torch.int32, device=device).reshape(
        batch, max_blocks
    )
    kv_lengths = torch.tensor(
        [max_blocks * block_size - 7, min(193, max_blocks * block_size // 2), 1],
        dtype=torch.int32,
        device=device,
    )
    meta = ops_cuda.attention.plan(
        ForwardMode.DECODE,
        torch.ones(batch, dtype=torch.int32, device=device),
        kv_lengths,
        block_table,
        block_size,
    )

    q = torch.randn(batch, heads, head_dim, dtype=tdtype, device=device)
    rel_states = torch.randn(batch, heads, d_rel, dtype=tdtype, device=device)
    rel_profile = torch.randn(d_rel, extent, dtype=tdtype, device=device)
    sinks = torch.randn(batch, heads, dtype=torch.float32, device=device)

    out_cuda = torch.empty_like(q)
    out_ref = torch.empty_like(q)
    ops_cuda.relative_attention.attend_paged(
        q, rel_states, rel_profile, sinks, buffers, meta, out_cuda, scale=scale
    )
    torch_rel.attend_paged(q, rel_states, rel_profile, sinks, buffers, meta, out_ref, scale=scale)
    torch.testing.assert_close(out_cuda, out_ref, atol=1.5e-2, rtol=1.5e-2)

    out_graph = torch.zeros_like(q)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ops_cuda.relative_attention.attend_paged(
            q, rel_states, rel_profile, sinks, buffers, meta, out_graph, scale=scale
        )
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_graph, out_cuda, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
@pytest.mark.parametrize("num_tokens", [1, 8, 128, 2048, 8191, 8192, 8193])
@pytest.mark.parametrize("top_k", [1, 2, 4, 8])
def test_inkling_moe_handles_routes_beyond_grid_y_limit(
    fmt: Any, num_tokens: int, top_k: int
) -> None:
    """F06: routes >= 65536 (e.g. T=8192, top_k=8) stay valid via grid-stride looping."""
    _require_cuda_dll()
    device = torch.device("cuda")
    hidden, inner, num_experts = 32, 32, 8
    x = torch.zeros((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    ids = torch.arange(top_k, dtype=torch.int32, device=device).repeat(num_tokens, 1)
    weights = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    if fmt == NVFP4:
        y = cuda_kernels.nvfp4_inkling_moe(
            x,
            torch.zeros((num_experts, 2 * inner, hidden // 2), dtype=torch.uint8, device=device),
            torch.ones((num_experts, 2 * inner, hidden // 16), device=device).to(
                torch.float8_e4m3fn
            ),
            torch.ones(num_experts, device=device),
            torch.ones(1, device=device),
            torch.zeros((num_experts, hidden, inner // 2), dtype=torch.uint8, device=device),
            torch.ones((num_experts, hidden, inner // 16), device=device).to(torch.float8_e4m3fn),
            torch.ones(num_experts, device=device),
            torch.ones(1, device=device),
            ids,
            weights,
            gate_cap=4.0,
            up_cap=25.0,
        )
    else:
        y = cuda_kernels.mxfp8_inkling_moe(
            x,
            torch.zeros((num_experts, 2 * inner, hidden), device=device).to(torch.float8_e4m3fn),
            torch.full(
                (num_experts, 2 * inner, hidden // 32), 127, dtype=torch.uint8, device=device
            ),
            torch.zeros((num_experts, hidden, inner), device=device).to(torch.float8_e4m3fn),
            torch.full((num_experts, hidden, inner // 32), 127, dtype=torch.uint8, device=device),
            ids,
            weights,
            gate_cap=4.0,
            up_cap=25.0,
        )
    torch.cuda.synchronize()
    assert y.count_nonzero().item() == 0


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
def test_inkling_moe_grid_stride_nonzero_tail_matches_reference(fmt: Any) -> None:
    """F06: non-zero route rows past index 65535 match Torch reference exactly."""
    _require_cuda_dll()
    device = torch.device("cuda")
    torch.manual_seed(314)
    hidden, inner, num_experts, top_k, num_tokens = 32, 32, 8, 8, 8193
    x = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=device)
    x[-4:] = torch.randn((4, hidden), dtype=torch.float32, device=device) * 0.5
    ids = torch.arange(top_k, dtype=torch.int32, device=device).repeat(num_tokens, 1)
    weights = torch.softmax(
        torch.randn((num_tokens, top_k), dtype=torch.float32, device=device), dim=-1
    )
    if fmt == NVFP4:
        gu_b = torch.randint(
            0, 256, (num_experts, 2 * inner, hidden // 2), dtype=torch.uint8, device=device
        )
        gu_s = (torch.rand((num_experts, 2 * inner, hidden // 16), device=device) + 0.5).to(
            torch.float8_e4m3fn
        )
        gu_a = torch.ones(num_experts, dtype=torch.float32, device=device)
        gu_d = torch.tensor([16.0], dtype=torch.float32, device=device)
        dn_b = torch.randint(
            0, 256, (num_experts, hidden, inner // 2), dtype=torch.uint8, device=device
        )
        dn_s = (torch.rand((num_experts, hidden, inner // 16), device=device) + 0.5).to(
            torch.float8_e4m3fn
        )
        dn_a = torch.ones(num_experts, dtype=torch.float32, device=device)
        dn_d = torch.tensor([16.0], dtype=torch.float32, device=device)
        got = cuda_kernels.nvfp4_inkling_moe(
            x,
            gu_b,
            gu_s,
            gu_a,
            gu_d,
            dn_b,
            dn_s,
            dn_a,
            dn_d,
            ids,
            weights,
            gate_cap=4.0,
            up_cap=25.0,
        )
        gu_dense = dequantize_modelopt_nvfp4(gu_b, gu_s, gu_a / gu_d[0], dtype=torch.float32)
        dn_dense = dequantize_modelopt_nvfp4(dn_b, dn_s, dn_a / dn_d[0], dtype=torch.float32)
    else:
        gu_w = (torch.randn((num_experts, 2 * inner, hidden), device=device) * 0.5).to(
            torch.float8_e4m3fn
        )
        gu_s = torch.randint(
            122, 126, (num_experts, 2 * inner, hidden // 32), dtype=torch.uint8, device=device
        )
        dn_w = (torch.randn((num_experts, hidden, inner), device=device) * 0.5).to(
            torch.float8_e4m3fn
        )
        dn_s = torch.randint(
            122, 126, (num_experts, hidden, inner // 32), dtype=torch.uint8, device=device
        )
        got = cuda_kernels.mxfp8_inkling_moe(
            x, gu_w, gu_s, dn_w, dn_s, ids, weights, gate_cap=4.0, up_cap=25.0
        )
        gu_dense = dequantize_mxfp8(gu_w, gu_s, dtype=torch.float32)
        dn_dense = dequantize_mxfp8(dn_w, dn_s, dtype=torch.float32)
    want_tail = _reference_moe(
        x[-4:], gu_dense, dn_dense, ids[-4:], weights[-4:], gate_cap=4.0, up_cap=25.0
    )
    torch.testing.assert_close(got[-4:], want_tail, atol=1e-4, rtol=1e-4)
    assert got[:-4].count_nonzero().item() == 0


@pytest.mark.parametrize("fmt", [NVFP4, MXFP8])
def test_inkling_moe_validates_buffers_and_non_contiguous_out(fmt: Any) -> None:
    """F07: reject mismatched out dtype/shape/device and invalid metadata; handle strided out."""
    _require_cuda_dll()
    device = torch.device("cuda")
    hidden, inner, num_experts, top_k, num_tokens = 32, 32, 4, 2, 8
    x = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device=device)
    ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32, device=device)
    weights = torch.full((num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
    if fmt == NVFP4:
        args: tuple[Any, ...] = (
            torch.zeros((num_experts, 2 * inner, hidden // 2), dtype=torch.uint8, device=device),
            torch.ones((num_experts, 2 * inner, hidden // 16), device=device).to(
                torch.float8_e4m3fn
            ),
            torch.ones(num_experts, dtype=torch.float32, device=device),
            torch.ones(1, dtype=torch.float32, device=device),
            torch.zeros((num_experts, hidden, inner // 2), dtype=torch.uint8, device=device),
            torch.ones((num_experts, hidden, inner // 16), device=device).to(torch.float8_e4m3fn),
            torch.ones(num_experts, dtype=torch.float32, device=device),
            torch.ones(1, dtype=torch.float32, device=device),
        )
        call: Any = cuda_kernels.nvfp4_inkling_moe
    else:
        args = (
            torch.zeros((num_experts, 2 * inner, hidden), device=device).to(torch.float8_e4m3fn),
            torch.full(
                (num_experts, 2 * inner, hidden // 32), 127, dtype=torch.uint8, device=device
            ),
            torch.zeros((num_experts, hidden, inner), device=device).to(torch.float8_e4m3fn),
            torch.full((num_experts, hidden, inner // 32), 127, dtype=torch.uint8, device=device),
        )
        call = cuda_kernels.mxfp8_inkling_moe

    with pytest.raises(ValueError, match="dtype"):
        call(
            x,
            *args,
            ids,
            weights,
            gate_cap=4.0,
            up_cap=25.0,
            out=torch.ones((num_tokens, hidden), dtype=torch.float32, device=device),
        )
    with pytest.raises(ValueError, match="shape"):
        call(
            x,
            *args,
            ids,
            weights,
            gate_cap=4.0,
            up_cap=25.0,
            out=torch.empty((num_tokens - 1, hidden), dtype=torch.bfloat16, device=device),
        )
    with pytest.raises(ValueError, match=r"device|on cuda"):
        call(
            x,
            *args,
            ids,
            weights,
            gate_cap=4.0,
            up_cap=25.0,
            out=torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device="cpu"),
        )
    bad_ids = ids[:, :1]
    with pytest.raises(ValueError, match="route_weights shape"):
        call(x, *args, bad_ids, weights, gate_cap=4.0, up_cap=25.0)

    backing = torch.full((num_tokens * 2, hidden), 7.0, dtype=torch.bfloat16, device=device)
    strided_out = backing[::2]
    assert not strided_out.is_contiguous()
    ret = call(x, *args, ids, weights, gate_cap=4.0, up_cap=25.0, out=strided_out)
    assert ret is strided_out
    assert strided_out.count_nonzero().item() == 0
    assert (backing[1::2] == 7.0).all()
