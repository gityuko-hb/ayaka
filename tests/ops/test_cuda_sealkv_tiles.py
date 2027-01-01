"""SealKV attention of several rows per request on Tensor Cores, against the reference."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402
from ayaka.kvcache.sealkv import (  # noqa: E402
    SEALKV_K2V2_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K4V4_CODEC,
    SEALKV_V2_K4V2_CODEC,
    SealKVPool,
    SealKVSpec,
    SealKVUnsealPlan,
    sealkv_ragged_reference,
)
from ayaka.utils.dtypes import DType  # noqa: E402

pytestmark = pytest.mark.gpu

CODECS = [SEALKV_K4V4_CODEC, SEALKV_K4V2_CODEC, SEALKV_K2V2_CODEC, SEALKV_V2_K4V2_CODEC]
#: Rows and cached tokens of each request.
STEPS = {
    "verify": ((5, 300), (4, 64), (1, 33)),
    "one-tile-many-requests": ((1, 40), (2, 17), (1, 1), (3, 200), (1, 16)),
    "chunk": ((70, 411), (1, 70)),
    "nothing-cached": ((4, 64), (3, 0), (2, 40)),
}


def _kernels() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available() or not hasattr(
        kernels._require_lib(),  # pyright: ignore[reportPrivateUsage]
        "ayaka_sealkv_paged_ragged_attention_ex",
    ):
        pytest.skip("ayaka_cuda_kernels without the tiled SealKV attention")
    return kernels


def _case(
    requests: tuple[tuple[int, int], ...],
    *,
    codec: str = SEALKV_K4V4_CODEC,
    heads: int = 8,
    kv_heads: int = 2,
    dim: int = 128,
    dtype: DType = DType.BF16,
    layout: KVLayoutKind = KVLayoutKind.NHD,
    hole: bool = False,
) -> tuple[Any, tuple[Any, ...]]:
    """A pool whose requests have sealed all full blocks but the first and the last."""
    torch.manual_seed(3)
    width = max(-(-length // 16) for _, length in requests) or 1
    blocks = len(requests) * width + 1
    spec = SealKVSpec(
        num_layers=1,
        num_kv_heads=kv_heads,
        head_dim=dim,
        dtype=dtype,
        layout=layout,
        codec=codec,
        sink_blocks=1,
        window_blocks=1,
    )
    pool = SealKVPool(spec, num_raw_blocks=blocks, num_sealed_blocks=blocks, device="cuda")
    buffers = pool.buffers(0)
    for raw in (buffers.raw_k, buffers.raw_v):
        raw.copy_(torch.randn_like(raw) * 0.5 + 0.3)
    i32 = {"dtype": torch.int32, "device": "cuda"}
    every = torch.arange(1, blocks, **i32)
    pool.seal_blocks(0, every, every)
    order = (1 + torch.randperm(blocks - 1)).tolist()
    table = [order[i * width : (i + 1) * width] for i in range(len(requests))]
    for row, (_, length) in zip(table, requests, strict=True):
        full = length // 16
        for at in range(1, full - 1):
            row[at] = -row[at]
        if hole and full > 4:
            row[3] = 0
    rows = [
        (request, max(length - count + i, 0))
        for request, (count, length) in enumerate(requests)
        for i in range(count)
    ]
    q = torch.randn((len(rows), heads, dim), device="cuda", dtype=buffers.raw_k.dtype)
    return pool, (
        q,
        torch.tensor(table, **i32),
        torch.tensor([length for _, length in requests], **i32),
        torch.tensor([request for request, _ in rows], **i32),
        torch.tensor([position for _, position in rows], **i32),
    )


def _run(pool: Any, step: tuple[Any, ...], out: Any, **options: Any) -> None:
    pool.ragged_attend(0, *step, out, scale=step[0].shape[2] ** -0.5, **options)


def _check(pool: Any, step: tuple[Any, ...], **options: Any) -> None:
    out = torch.full_like(step[0], float("nan"))
    _run(pool, step, out, **options)
    q, *rest = step
    expected = sealkv_ragged_reference(
        q, pool.buffers(0), *rest, scale=q.shape[2] ** -0.5, **options
    )
    torch.testing.assert_close(out.float(), expected.float(), rtol=1.2e-2, atol=1.2e-2)


@pytest.mark.parametrize("name", STEPS)
@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("dim", [64, 128, 192, 256])
def test_every_row_attends_to_its_own_tokens(name: str, codec: str, dim: int) -> None:
    _kernels()
    _check(*_case(STEPS[name], codec=codec, dim=dim))


@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("dtype", [DType.BF16, DType.FP16])
@pytest.mark.parametrize("name", ["verify", "chunk"])
def test_layouts_windows_sinks_and_holes(layout: KVLayoutKind, dtype: DType, name: str) -> None:
    _kernels()
    case = _case(STEPS[name], dtype=dtype, layout=layout, hole=True)
    sinks = torch.randn(8, device="cuda")
    _check(*case, sinks=sinks)
    _check(*case, window=53, sinks=sinks)


@pytest.mark.parametrize(("heads", "kv_heads"), [(4, 4), (32, 8), (28, 4), (32, 1)])
def test_heads_that_share_keys(heads: int, kv_heads: int) -> None:
    _kernels()
    _check(*_case(STEPS["verify"], heads=heads, kv_heads=kv_heads, dim=64))


def test_a_graph_replays_the_eager_step() -> None:
    _kernels()
    pool, step = _case(((5, 900), (3, 200)))
    eager, out = torch.empty_like(step[0]), torch.empty_like(step[0])
    _run(pool, step, eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(pool, step, out)
    for _ in range(12):
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out, eager)


@pytest.mark.parametrize("chunk", [40, 300])
def test_a_mixed_step_decodes_its_last_rows_on_their_own(
    chunk: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chunk decodes its sealed blocks once if it is long, and never those of the others."""
    kernels = _kernels()
    pool, step = _case(((chunk, 411), (1, 70), (1, 300)))
    q, table, *rest = step
    rows = [[int(block) for block in row] for row in table.tolist()]
    decoded: list[int] = []
    decode = pool.decode_attend

    def counted(layer: int, q: Any, *args: Any, **named: Any) -> None:
        decoded.append(q.shape[0])
        decode(layer, q, *args, **named)

    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("not for this chunk")

    long = chunk >= 128
    unused = "sealkv_paged_ragged_attention" if long else "sealkv_unseal_blocks"
    monkeypatch.setattr(kernels, unused, refuse)
    monkeypatch.setattr(pool, "decode_attend", counted)
    out = torch.full_like(q, float("nan"))
    pool.ragged_attend(
        0,
        *step,
        out,
        scale=q.shape[2] ** -0.5,
        host_rows=(chunk, 1, 1),
        host_lengths=(411, 70, 300),
        unseal=SealKVUnsealPlan.of(rows[:1], "cuda") if long else None,
    )
    assert decoded == [2]
    expected = sealkv_ragged_reference(q, pool.buffers(0), table, *rest, scale=q.shape[2] ** -0.5)
    torch.testing.assert_close(out.float(), expected.float(), rtol=1.2e-2, atol=1.2e-2)
