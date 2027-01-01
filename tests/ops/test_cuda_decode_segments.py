"""Decode attention that gives a request the same bits whatever else is in the batch."""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402
from ayaka.ops.backends.cuda import _workspaces, attention, kernels  # noqa: E402
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers  # noqa: E402

pytestmark = pytest.mark.gpu

LENGTHS = (0, 1, 17, 129, 640, 5000, 2048, 33)


@pytest.fixture(autouse=True)
def _needs_the_kernel() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not kernels.has_decode_segments():
        pytest.skip("native library has no decode attention over segments")


class Step(NamedTuple):
    q: Any
    table: Any
    lengths: Any
    buffers: KVBuffers
    sinks: Any
    window: int | None

    @property
    def scale(self) -> float:
        return float(self.q.shape[2] ** -0.5)

    def run(self, rows: slice = slice(None), pieces: int | None = None) -> Any:
        q = self.q[rows]
        out = torch.full_like(q, 9.0)
        assert kernels.paged_decode_segments(
            q,
            self.buffers.k,
            self.buffers.v,
            self.table[rows],
            self.lengths[rows],
            out,
            block_size=self.buffers.block_size,
            layout=self.buffers.layout,
            is_fp8=self.buffers.codec == FP8_E4M3_CODEC,
            scale=self.scale,
            k_scale=self.buffers.k_scale,
            v_scale=self.buffers.v_scale,
            window=self.window,
            sinks=self.sinks,
            pieces=pieces,
        )
        return out


def _step(
    heads: int,
    kv_heads: int,
    dim: int,
    *,
    fp8: bool = False,
    layout: KVLayoutKind = KVLayoutKind.NHD,
    dtype: Any = torch.bfloat16,
    block_size: int = 16,
    window: int | None = None,
    with_sinks: bool = False,
    lengths: tuple[int, ...] = LENGTHS,
) -> Step:
    torch.manual_seed(heads * dim + kv_heads)
    width = -(-max(lengths) // block_size)
    blocks = len(lengths) * width + 1
    shape = (
        (blocks, block_size, kv_heads, dim)
        if layout is KVLayoutKind.NHD
        else (blocks, kv_heads, block_size, dim)
    )
    stored = torch.float8_e4m3fn if fp8 else dtype
    k, v = (torch.randn(shape, device="cuda").mul(0.5).to(stored) for _ in range(2))
    table = torch.randperm(blocks - 1, device="cuda").int() + 1
    return Step(
        torch.randn(len(lengths), heads, dim, dtype=dtype, device="cuda"),
        table.view(len(lengths), width),
        torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        KVBuffers(
            k=k,
            v=v,
            layout=layout,
            codec=FP8_E4M3_CODEC if fp8 else RAW_CODEC,
            k_scale=0.7 if fp8 else 1.0,
            v_scale=1.3 if fp8 else 1.0,
        ),
        torch.randn(heads, device="cuda") if with_sinks else None,
        window,
    )


def _expected(step: Step) -> Any:
    """The same attention in FP64, one request after the other."""
    buffers, out = step.buffers, torch.zeros_like(step.q, dtype=torch.float64)
    size, group = buffers.block_size, step.q.shape[1] // buffers.num_kv_heads
    for row, length in enumerate(step.lengths.tolist()):
        if not length:
            continue
        start = max(0, length - step.window) if step.window else 0
        used = step.table[row, : -(-length // size)].long()
        keys, values = (
            (t[used] if buffers.layout is KVLayoutKind.NHD else t[used].transpose(1, 2))
            .float()
            .flatten(0, 1)[start:length]
            .repeat_interleave(group, dim=1)
            .double()
            * factor
            for t, factor in ((buffers.k, buffers.k_scale), (buffers.v, buffers.v_scale))
        )
        scores = torch.einsum("hd,thd->ht", step.q[row].double(), keys) * step.scale
        if step.sinks is not None:  # a token with this score and no value
            scores = torch.cat([scores, step.sinks.double()[:, None]], dim=1)
            values = torch.cat([values, torch.zeros_like(values[:1])])
        out[row] = torch.einsum("ht,thd->hd", scores.softmax(-1), values)
    return out


@pytest.mark.parametrize(
    ("heads", "kv_heads", "dim"),
    [(32, 8, 128), (28, 4, 128), (16, 16, 64), (16, 8, 256), (9, 1, 64), (16, 2, 256)],
)
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("limits", ["all tokens", "window and sinks"])
def test_the_number_of_blocks_changes_no_bit(
    heads: int, kv_heads: int, dim: int, fp8: bool, limits: str
) -> None:
    some = limits != "all tokens"
    step = _step(heads, kv_heads, dim, fp8=fp8, window=300 if some else None, with_sinks=some)
    chosen = step.run()
    torch.testing.assert_close(chosen.double(), _expected(step), atol=8e-3, rtol=0)
    for pieces in (1, 2, 3, 7, 16, 32):
        assert torch.equal(step.run(pieces=pieces), chosen), pieces


@pytest.mark.parametrize("fp8", [False, True])
def test_other_requests_change_no_bit(fp8: bool) -> None:
    step = _step(28, 4, 128, fp8=fp8)
    together = step.run()
    for first in range(len(LENGTHS)):
        assert torch.equal(step.run(slice(first, first + 1)), together[first : first + 1])
    many = step._replace(
        q=step.q.repeat(8, 1, 1), table=step.table.repeat(8, 1), lengths=step.lengths.repeat(8)
    )
    assert torch.equal(many.run(), together.repeat(8, 1, 1))
    assert attention.decode_bucket_compatible(3, 32)


@pytest.mark.parametrize(
    ("layout", "dtype", "block_size"),
    [
        (KVLayoutKind.HND, torch.bfloat16, 16),
        (KVLayoutKind.NHD, torch.float16, 16),
        (KVLayoutKind.NHD, torch.bfloat16, 64),
        (KVLayoutKind.HND, torch.float16, 24),
    ],
)
def test_layouts_types_and_block_sizes(layout: KVLayoutKind, dtype: Any, block_size: int) -> None:
    step = _step(16, 4, 128, layout=layout, dtype=dtype, block_size=block_size)
    torch.testing.assert_close(step.run().double(), _expected(step), atol=8e-3, rtol=0)


@pytest.mark.parametrize("pieces", [2, 32])
def test_the_counters_are_zero_again(pieces: int) -> None:
    step = _step(16, 4, 128)
    step.run(pieces=pieces)
    stream = int(torch.cuda.current_stream().cuda_stream)
    counters = _workspaces.counter_workspace(step.q.device, stream, 1)
    assert not bool(counters.any())


@pytest.mark.parametrize("bucket", [1, 2, 8])
def test_a_graph_gives_the_bits_of_an_eager_step(bucket: int) -> None:
    step = _step(28, 4, 128, lengths=(700, 4000, 129))
    out = torch.empty(bucket, 28, 128, dtype=torch.bfloat16, device="cuda")
    q = torch.zeros_like(out)
    meta = attention.graph_metadata(bucket, step.table.shape[1], 16, torch.device("cuda"))
    attention.attend(q, step.buffers, meta, out, scale=step.scale)
    # Two layers: what the first one leaves in its scratch memory must not reach the second.
    second = torch.empty_like(out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attention.attend(q, step.buffers, meta, out, scale=step.scale)
        attention.attend(q, step.buffers, meta, second, scale=step.scale)
    lengths = torch.zeros(bucket, dtype=torch.int32)
    table = torch.zeros(bucket, step.table.shape[1], dtype=torch.int32)
    for taken in (slice(0, 3), slice(1, 2), slice(0, 2), slice(0, 1)):
        rows = taken.stop - taken.start
        if rows > bucket:
            continue
        lengths.zero_()
        lengths[:rows] = step.lengths[taken].cpu()
        table[:rows] = step.table[taken].cpu()
        q.zero_()
        q[:rows] = step.q[taken]
        attention.update_graph_metadata(meta, lengths, table)
        graph.replay()
        torch.cuda.synchronize()
        for result in (out, second):
            assert torch.equal(result[:rows], step.run(taken))
            assert not bool(result[rows:].any())


@pytest.mark.parametrize(("dim", "dtype"), [(192, torch.bfloat16), (128, torch.float32)])
def test_what_the_kernel_does_not_take_is_left_to_the_other_one(dim: int, dtype: Any) -> None:
    step = _step(8, 4, dim, dtype=dtype, lengths=(40, 300))
    with pytest.raises(AssertionError):
        step.run()
    meta = attention.graph_metadata(2, step.table.shape[1], 16, torch.device("cuda"))
    attention.update_graph_metadata(meta, step.lengths.cpu(), step.table.cpu())
    out = torch.empty_like(step.q)
    attention.attend(step.q, step.buffers, meta, out, scale=step.scale)
    torch.testing.assert_close(out.double(), _expected(step), atol=8e-3, rtol=0)
