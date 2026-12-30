"""Relative attention against the formula written out key by key."""

from __future__ import annotations

import math
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import ForwardMode, KVLayoutKind  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.ops.backends.torch import relative_attention as implementation  # noqa: E402
from ayaka.ops.kvcache import KVBuffers  # noqa: E402
from ayaka.ops.relative_attention import WindowSpan  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402

pytestmark = pytest.mark.unit

HEADS, KV_HEADS, DIM, REL = 4, 2, 8, 3
SCALE = DIM**-0.5


def _ops() -> Any:
    return load_backend(["torch"], device="cpu", dtype=DType.FP32)


class _Sequence:
    """Random inputs of every position of one request, and the expected output."""

    def __init__(self, length: int, extent: int, *, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.q = torch.randn(length, HEADS, DIM)
        self.k, self.v = torch.randn(2, length, KV_HEADS, DIM).unbind(0)
        self.rel, self.sinks = torch.randn(length, HEADS, REL), torch.randn(length, HEADS)
        self.profile = torch.randn(REL, extent)
        self.kv = torch.cat((self.k, self.v), dim=1)

    def expected(self, window: int | None) -> Any:
        length = len(self.q)
        out = torch.zeros_like(self.q)
        for n in range(length):
            first = 0 if window is None else max(0, n - window + 1)
            for h in range(HEADS):
                kv_head = h * KV_HEADS // HEADS
                logits = [float(self.sinks[n, h])]
                for j in range(first, n + 1):
                    logit = SCALE * float(self.q[n, h] @ self.k[j, kv_head])
                    if n - j < self.profile.shape[1]:
                        logit += float(self.rel[n, h] @ self.profile[:, n - j])
                    logits.append(logit)
                total = sum(math.exp(x) for x in logits)
                for j, logit in zip(range(first, n + 1), logits[1:], strict=True):
                    out[n, h] += math.exp(logit) / total * self.v[j, kv_head]
        return out


def _windowed(sequence: _Sequence, window: int, chunks: list[int], *, decode: bool) -> Any:
    """Run the ring over ``chunks``, then row by row for what is left when ``decode``."""
    ops = _ops().relative_attention
    ring = torch.full((3, 2 * KV_HEADS, window, DIM), float("nan"))
    ring[2] = 0.0
    out = torch.zeros_like(sequence.q)
    start = 0
    sizes = [*chunks, *([1] * (len(sequence.q) - sum(chunks)) if decode else [])]
    for index, count in enumerate(sizes):
        rows = slice(start, start + count)
        spans = None if decode and index >= len(chunks) else (WindowSpan(2, 0, count, start),)
        ops.attend_window(
            sequence.q[rows],
            sequence.kv[rows],
            sequence.rel[rows],
            sequence.profile,
            sequence.sinks[rows],
            ring,
            out[rows],
            scale=SCALE,
            slots=torch.tensor([2]),
            positions=torch.arange(start, start + count),
            spans=spans,
        )
        start += count
    return out


@pytest.mark.parametrize("length", [7, 8, 9, 30])
def test_window_matches_the_formula_around_its_boundary(length: int) -> None:
    sequence = _Sequence(length, 8)

    out = _windowed(sequence, 8, [length], decode=False)

    torch.testing.assert_close(out, sequence.expected(8), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("chunks", [[1], [5, 3], [8], [9, 1, 20], [30]])
def test_window_does_not_depend_on_how_the_prompt_is_cut(chunks: list[int]) -> None:
    sequence = _Sequence(40, 8)

    out = _windowed(sequence, 8, chunks, decode=True)

    torch.testing.assert_close(out, sequence.expected(8), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("length", [1023, 1024, 1025, 3000])
def test_window_of_1024_matches_full_attention_with_a_mask(
    length: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    sequence = _Sequence(length, 1024)
    distance = torch.arange(length)[:, None] - torch.arange(length)[None, :]
    group = HEADS // KV_HEADS
    keys = sequence.k.repeat_interleave(group, dim=1).transpose(0, 1)
    values = sequence.v.repeat_interleave(group, dim=1).transpose(0, 1)
    logits = sequence.q.transpose(0, 1) @ keys.transpose(1, 2) * SCALE
    bias = (sequence.rel @ sequence.profile).transpose(0, 1)
    logits += bias.gather(-1, distance.clamp(0, 1023).expand(HEADS, -1, -1))
    logits.masked_fill_((distance < 0) | (distance >= 1024), float("-inf"))
    weights = torch.cat((logits, sequence.sinks.t()[..., None]), dim=-1).softmax(-1)[..., :-1]
    want = (weights @ values).transpose(0, 1)

    whole = _windowed(sequence, 1024, [length], decode=False)
    decoded = _windowed(sequence, 1024, [length - 3], decode=True)

    torch.testing.assert_close(whole, want, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(decoded, want, rtol=1e-4, atol=1e-5)


def _paged(sequence: _Sequence, chunks: list[int], *, layout: KVLayoutKind) -> Any:
    ops = _ops()
    length, block = len(sequence.q), 4
    pages = -(-length // block)
    shape = (pages + 1, block, KV_HEADS, DIM)
    if layout is KVLayoutKind.HND:
        shape = (pages + 1, KV_HEADS, block, DIM)
    buffers = KVBuffers(
        torch.full(shape, float("nan")), torch.full(shape, float("nan")), layout, "raw"
    )
    table = torch.arange(pages, 0, -1, dtype=torch.int32)[None]
    out = torch.zeros_like(sequence.q)
    start = 0
    for count in [*chunks, *([1] * (length - sum(chunks)))]:
        rows = slice(start, start + count)
        mode = ForwardMode.PREFILL if start < sum(chunks) else ForwardMode.DECODE
        meta = ops.attention.plan(
            mode,
            torch.tensor([count], dtype=torch.int32),
            torch.tensor([start + count], dtype=torch.int32),
            table,
            block,
        )
        ops.kvcache.store(sequence.k[rows], sequence.v[rows], buffers, meta)
        ops.relative_attention.attend_paged(
            sequence.q[rows],
            sequence.rel[rows],
            sequence.profile,
            sequence.sinks[rows],
            buffers,
            meta,
            out[rows],
            scale=SCALE,
        )
        start += count
    return out


@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("chunks", [[25], [5, 2, 10], [1]])
def test_paged_matches_the_formula_past_the_extent(chunks: list[int], layout: KVLayoutKind) -> None:
    sequence = _Sequence(25, 6)  # keys more than five tokens back have no bias

    out = _paged(sequence, chunks, layout=layout)

    torch.testing.assert_close(out, sequence.expected(None), rtol=1e-5, atol=1e-5)


def test_paged_does_not_depend_on_the_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    sequence = _Sequence(25, 6)
    whole = _paged(sequence, [20], layout=KVLayoutKind.NHD)
    monkeypatch.setattr(implementation, "_QUERY_TILE", 3)
    monkeypatch.setattr(implementation, "_KEY_TILE_BYTES", 1)

    tiled = _paged(sequence, [20], layout=KVLayoutKind.NHD)

    torch.testing.assert_close(tiled, whole, rtol=1e-5, atol=1e-6)


def test_a_verify_step_attends_up_to_each_row() -> None:
    """Two draft windows and a padding request in one step, over what a prefill stored."""
    sequence = _Sequence(11, 6)
    ops = _ops()
    buffers = KVBuffers(
        torch.full((8, 4, KV_HEADS, DIM), float("nan")),
        torch.full((8, 4, KV_HEADS, DIM), float("nan")),
        KVLayoutKind.NHD,
        "raw",
    )
    lengths = (11, 6)  # tokens of each request after the step
    rows = (3, 4)
    table = torch.tensor([[5, 2, 7], [3, 1, 0], [0, 0, 0]], dtype=torch.int32)
    for request, (length, count) in enumerate(zip(lengths, rows, strict=True)):
        past = length - count
        meta = ops.attention.plan(
            ForwardMode.PREFILL,
            torch.tensor([past]),
            torch.tensor([past]),
            table[request : request + 1],
            4,
        )
        ops.kvcache.store(sequence.k[:past], sequence.v[:past], buffers, meta)

    meta = ops.attention.verify_graph_metadata(9, 3, 3, 4, torch.device("cpu"))
    ops.attention.update_verify_graph_metadata(
        meta,
        torch.tensor([*rows, 2], dtype=torch.int32),
        torch.tensor([*lengths, 0], dtype=torch.int32),
        table,
    )
    picked = torch.tensor([8, 9, 10, 2, 3, 4, 5, 0, 0])
    ops.kvcache.store(sequence.k[picked], sequence.v[picked], buffers, meta)
    out = torch.empty(9, HEADS, DIM)
    ops.relative_attention.attend_paged(
        sequence.q[picked],
        sequence.rel[picked],
        sequence.profile,
        sequence.sinks[picked],
        buffers,
        meta,
        out,
        scale=SCALE,
    )

    torch.testing.assert_close(out[:7], sequence.expected(None)[picked[:7]], rtol=1e-4, atol=1e-5)
    assert not out[7:].any()  # padding sees nothing


def test_a_ring_with_spare_entries_forgets_refused_rows() -> None:
    """Windows of four rows, of which one, two, ... are kept, against one row at a time."""
    window, drafts = 8, 3
    sequence, refused = _Sequence(40, window), _Sequence(40, window, seed=1)
    ops = _ops().relative_attention
    ring = torch.zeros(3, 2 * KV_HEADS, window + drafts, DIM)
    out = torch.zeros_like(sequence.q)
    start, turn = 0, 0
    while start < 40:
        kept = min(1 + turn % (drafts + 1), 40 - start)
        count = min(drafts + 1, 40 - start)
        at = torch.arange(start, start + count)
        good = (torch.arange(count) < kept)[:, None, None]
        step = torch.empty(count, HEADS, DIM)
        ops.attend_window(
            sequence.q[at],
            torch.where(good, sequence.kv[at], 100 * refused.kv[at]),
            sequence.rel[at],
            sequence.profile,
            sequence.sinks[at],
            ring,
            step,
            scale=SCALE,
            slots=torch.full((count,), 2),
            positions=at,
            spans=None,
        )
        out[at[:kept]] = step[:kept]
        start, turn = start + kept, turn + 1

    torch.testing.assert_close(out, sequence.expected(window), rtol=1e-4, atol=1e-5)
