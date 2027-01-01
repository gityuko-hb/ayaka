"""Decoding requests that begin with the same cache blocks read them together."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import ForwardMode, KVLayoutKind  # noqa: E402
from ayaka.ops.backends.cuda import attention, kernels  # noqa: E402
from ayaka.ops.backends.cuda._shared_prefix import MIN_REQUESTS, shared_places  # noqa: E402
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers  # noqa: E402

BLOCK = 16


class Requests(NamedTuple):
    """Block tables and lengths of a step, and the blocks they use."""

    table: Any
    lengths: Any
    blocks: int


def _requests(*groups: tuple[int, int, tuple[int, ...]], shuffled: bool = True) -> Requests:
    """Requests in groups of ``(count, common blocks, own tokens)``, in no particular order.

    The own tokens are taken in turn. A group without common blocks is one of single requests.
    """
    rng = np.random.default_rng(7)
    rows: list[list[int]] = []
    lengths: list[int] = []
    used = 1
    for count, common, own in groups:
        beginning = list(range(used, used + common))
        used += common
        for index in range(count):
            tokens = own[index % len(own)]
            rest = -(-tokens // BLOCK)
            rows.append([*beginning, *range(used, used + rest)])
            lengths.append(common * BLOCK + tokens)
            used += rest
    table = np.zeros((len(rows), max(len(row) for row in rows) + 1), dtype=np.int32)
    for index, row in enumerate(rows):
        table[index, : len(row)] = row
    order = rng.permutation(len(rows)) if shuffled else np.arange(len(rows))
    return Requests(table[order], np.array(lengths, dtype=np.int32)[order], used)


def _names(places: Any) -> list[tuple[set[int], int]]:
    """The groups in ``places`` as ``(requests, common stages)``, checking how they are stored."""
    found: list[tuple[set[int], int]] = []
    for start in sorted({int(s) for r, s in zip(places[0], places[1], strict=True) if r >= 0}):
        at = np.flatnonzero((places[1] == start) & (places[0] >= 0))
        assert at[0] == start
        assert np.array_equal(at, np.arange(start, start + len(at)))
        assert len(set(places[2, at].tolist())) == 1
        found.append(({int(r) for r in places[0, at]}, int(places[2, start])))
    empty = np.flatnonzero(places[0] < 0)
    assert np.array_equal(empty, np.arange(len(places[0]) - len(empty), len(places[0])))
    return found


@pytest.mark.unit
def test_groups_are_found_in_the_block_tables() -> None:
    step = _requests((9, 400, (1, 20, 300)), (3, 0, (4000,)), (8, 450, (5,)))
    places = shared_places(step.table, step.lengths, BLOCK)
    assert places is not None
    starts = step.table[:, 0]
    groups = {stages: members for members, stages in _names(places)}
    assert sorted(groups) == [400, 450]
    for members in groups.values():
        assert len({int(starts[row]) for row in members}) == 1
    assert [len(groups[stages]) for stages in (400, 450)] == [9, 8]


@pytest.mark.unit
def test_a_longer_beginning_of_some_requests_wins_if_it_saves_more() -> None:
    # All 16 begin with 300 blocks; 8 of them go on with the same 700.
    step = _requests((16, 300, (1,)), shuffled=False)
    table = np.zeros((16, 1001), dtype=np.int32)
    table[:, :301] = step.table[:, :301]
    table[:8, 300:1000] = np.arange(1000, 1700)
    table[:8, 1000] = np.arange(2000, 2008)
    lengths = np.array([1000 * BLOCK + 1] * 8 + [300 * BLOCK + 1] * 8, dtype=np.int32)
    places = shared_places(table, lengths, BLOCK)
    assert _names(places) == [(set(range(8)), 1000)]
    # With 50 more blocks instead of 700 it is better that all of them stay together.
    lengths[:8] = 350 * BLOCK + 1
    assert _names(shared_places(table, lengths, BLOCK)) == [(set(range(16)), 300)]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("groups", "reason"),
    [
        (((MIN_REQUESTS - 1, 2000, (1,)),), "too few requests"),
        (((16, 100, (1,)),), "too few common tokens"),
        (((16, 400, (4000,)),), "too many tokens of their own"),
        (((16, 0, (2000,)),), "nothing in common"),
    ],
)
def test_no_group_where_it_does_not_pay(groups: Any, reason: str) -> None:
    step = _requests(*groups)
    assert shared_places(step.table, step.lengths, BLOCK) is None, reason


@pytest.mark.unit
def test_rows_without_a_request_and_partly_filled_blocks_are_not_common() -> None:
    step = _requests((9, 500, (1,)))
    lengths, table = step.lengths.copy(), step.table.copy()
    lengths[2] = 0
    table[2] = 0
    (members, stages), *rest = _names(shared_places(table, lengths, BLOCK))
    assert not rest
    assert members == set(range(9)) - {2}
    assert stages == 500
    lengths[3] = 499 * BLOCK + 15  # one request has not filled the last common block
    assert _names(shared_places(table, lengths, BLOCK))[0][1] == 499


@pytest.fixture
def _gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if not attention.shares_prefixes():
        pytest.skip("native library cannot read common tokens once")


class Layer(NamedTuple):
    q: Any
    buffers: KVBuffers
    sinks: Any

    @property
    def scale(self) -> float:
        return float(self.q.shape[2] ** -0.5)


def _layer(
    requests: Requests,
    heads: int = 32,
    kv_heads: int = 8,
    dim: int = 128,
    *,
    fp8: bool = False,
    layout: KVLayoutKind = KVLayoutKind.NHD,
    dtype: Any = torch.bfloat16,
    with_sinks: bool = False,
) -> Layer:
    torch.manual_seed(heads * dim + kv_heads)
    nhd = layout is KVLayoutKind.NHD
    shape = (requests.blocks, *((BLOCK, kv_heads) if nhd else (kv_heads, BLOCK)), dim)
    stored = torch.float8_e4m3fn if fp8 else dtype
    k, v = (torch.randn(shape, device="cuda").mul(0.5).to(stored) for _ in range(2))
    codec = FP8_E4M3_CODEC if fp8 else RAW_CODEC
    scales = (0.7, 1.3) if fp8 else (1.0, 1.0)
    return Layer(
        torch.randn(len(requests.lengths), heads, dim, dtype=dtype, device="cuda"),
        KVBuffers(k, v, layout, codec, *scales),
        torch.randn(heads, device="cuda") if with_sinks else None,
    )


def _expected(requests: Requests, layer: Layer) -> Any:
    """The same attention in FP64, one request after the other."""
    buffers, out = layer.buffers, torch.zeros_like(layer.q, dtype=torch.float64)
    group = layer.q.shape[1] // buffers.num_kv_heads
    for row, length in enumerate(requests.lengths.tolist()):
        if not length:
            continue
        used = torch.from_numpy(requests.table[row, : -(-length // BLOCK)]).long().cuda()
        keys, values = (
            (t[used] if buffers.layout is KVLayoutKind.NHD else t[used].transpose(1, 2))
            .float()
            .flatten(0, 1)[:length]
            .repeat_interleave(group, dim=1)
            .double()
            * factor
            for t, factor in ((buffers.k, buffers.k_scale), (buffers.v, buffers.v_scale))
        )
        scores = torch.einsum("hd,thd->ht", layer.q[row].double(), keys) * layer.scale
        if layer.sinks is not None:
            scores = torch.cat([scores, layer.sinks.double()[:, None]], dim=1)
            values = torch.cat([values, torch.zeros_like(values[:1])])
        out[row] = torch.einsum("ht,thd->hd", scores.softmax(-1), values)
    return out


def _eager(requests: Requests, layer: Layer, *, share: bool) -> tuple[Any, Any]:
    """The output of an eager decode step and its plan."""
    table, lengths = torch.from_numpy(requests.table), torch.from_numpy(requests.lengths)
    ones = torch.ones_like(lengths)
    meta = attention.plan(
        ForwardMode.DECODE,
        ones.cuda(),
        lengths.cuda(),
        table.cuda(),
        BLOCK,
        host_inputs=(ones, lengths, table),
        share_prefixes=share,
    )
    out = torch.full_like(layer.q, 9.0)
    attention.attend(layer.q, layer.buffers, meta, out, scale=layer.scale, sinks=layer.sinks)
    return out, meta.plan


MIXTURE = ((9, 400, (1, 20, 300)), (3, 0, (1, 2000, 333)), (8, 450, (5, 16)))


@pytest.mark.gpu
@pytest.mark.usefixtures("_gpu")
@pytest.mark.parametrize(
    ("heads", "kv_heads", "dim"),
    [(32, 8, 128), (28, 4, 128), (16, 16, 64), (32, 32, 128), (16, 8, 256), (9, 1, 64)],
)
@pytest.mark.parametrize("fp8", [False, True])
def test_groups_and_single_requests_in_a_step(
    heads: int, kv_heads: int, dim: int, fp8: bool
) -> None:
    requests = _requests(*MIXTURE)
    layer = _layer(requests, heads, kv_heads, dim, fp8=fp8, with_sinks=heads == 28)
    out, plan = _eager(requests, layer, share=True)
    assert plan.shared is not None
    torch.testing.assert_close(out.double(), _expected(requests, layer), atol=8e-3, rtol=0)
    # A request in no group is rounded as in any other step.
    alone = plan.shared.alone.cpu() > 0
    assert int(alone.sum()) == 3
    separate, plan = _eager(requests, layer, share=False)
    assert plan.shared is None
    assert torch.equal(out.cpu()[alone], separate.cpu()[alone])


@pytest.mark.gpu
@pytest.mark.usefixtures("_gpu")
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
def test_layout_and_fp16(layout: KVLayoutKind) -> None:
    requests = _requests(*MIXTURE)
    layer = _layer(requests, layout=layout, dtype=torch.float16)
    out, plan = _eager(requests, layer, share=True)
    assert plan.shared is not None
    torch.testing.assert_close(out.double(), _expected(requests, layer), atol=8e-3, rtol=0)


@pytest.mark.gpu
@pytest.mark.usefixtures("_gpu")
def test_a_graph_follows_the_groups_of_each_step() -> None:
    bucket = 24
    steps = [
        _requests(*MIXTURE),
        _requests((5, 0, (700, 30))),  # no group
        _requests((16, 210, (3,))),
        _requests((12, 300, (40, 250)), (12, 290, (1,))),
    ]
    blocks = max(step.blocks for step in steps)
    width = max(step.table.shape[1] for step in steps)
    layer = _layer(Requests(steps[0].table, np.zeros(bucket, dtype=np.int32), blocks))
    meta = attention.graph_metadata(bucket, width, BLOCK, torch.device("cuda"), share_prefixes=True)
    outs = [torch.empty_like(layer.q) for _ in range(2)]
    attention.attend(layer.q, layer.buffers, meta, outs[0], scale=layer.scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for out in outs:  # two layers use the same scratch memory one after the other
            attention.attend(layer.q, layer.buffers, meta, out, scale=layer.scale)
    for step in (*steps, steps[0]):
        rows = len(step.lengths)
        table = np.zeros((bucket, width), dtype=np.int32)
        table[:rows, : step.table.shape[1]] = step.table
        lengths = np.zeros(bucket, dtype=np.int32)
        lengths[:rows] = step.lengths
        attention.update_graph_metadata(meta, torch.from_numpy(lengths), torch.from_numpy(table))
        graph.replay()
        torch.cuda.synchronize()
        expected = _expected(Requests(table, lengths, blocks), layer)
        for out in outs:
            torch.testing.assert_close(out.double(), expected, atol=8e-3, rtol=0)
        assert torch.equal(outs[0], outs[1])


@pytest.mark.gpu
@pytest.mark.usefixtures("_gpu")
def test_the_decoding_requests_of_a_mixed_step() -> None:
    """A chunk of one prompt comes first, then one row of every decoding request."""
    chunk, prompt = 48, 200
    requests = _requests((1, 0, (prompt,)), (12, 300, (1, 40)), (2, 0, (70,)), shuffled=False)
    layer = _layer(requests)
    rows = np.array([chunk, *[1] * 14], dtype=np.int32)
    counts, lengths, table = map(torch.from_numpy, (rows, requests.lengths, requests.table))
    meta = attention.plan(
        ForwardMode.MIXED,
        counts.cuda(),
        lengths.cuda(),
        table.cuda(),
        BLOCK,
        host_inputs=(counts, lengths, table),
        share_prefixes=True,
    )
    plan: Any = meta.plan
    assert int((plan.shared.places[0] >= 0).sum()) == 12
    q = torch.cat([torch.randn_like(layer.q[:1]).expand(chunk - 1, -1, -1), layer.q])
    out = torch.empty_like(q)
    attention.attend(q, layer.buffers, meta, out, scale=layer.scale)
    # The last row of the chunk and the decoding requests see all that is cached for them.
    expected = _expected(requests, layer)
    torch.testing.assert_close(out[chunk - 1 :].double(), expected, atol=8e-3, rtol=0)


@pytest.mark.gpu
@pytest.mark.usefixtures("_gpu")
def test_common_tokens_are_added_in_the_order_of_a_row_of_its_own() -> None:
    """Without scratch memory nothing is split, and a shared walk then changes no bit."""
    requests = _requests((16, 210, (1, 20, 90)))
    layer = _layer(requests)
    places = torch.from_numpy(shared_places(requests.table, requests.lengths, BLOCK)).cuda()
    table, lengths = (torch.from_numpy(t).cuda() for t in (requests.table, requests.lengths))
    library = kernels._require_lib()
    buffers, heads, dim = layer.buffers, layer.q.shape[1], layer.q.shape[2]
    shape = (
        heads,
        buffers.num_kv_heads,
        dim,
        BLOCK,
        table.shape[1],
        0,
        kernels._dtype_code(layer.q),
    )
    both = []
    for shared in (True, False):
        out = torch.zeros_like(layer.q)
        rows = torch.arange(16, dtype=torch.int32, device="cuda")
        cache = (layer.q.data_ptr(), buffers.k.data_ptr(), buffers.v.data_ptr())
        tail = (layer.scale, 1.0, 1.0)
        if shared:
            status = library.ayaka_paged_decode_shared(
                *cache, table.data_ptr(), lengths.data_ptr(), places.data_ptr(), None,
                out.data_ptr(), 16, *shape, 0, *tail, None, 0, None,
            )  # fmt: skip
        else:
            last = lengths - 1
            status = library.ayaka_paged_ragged_attention_ex(
                *cache, table.data_ptr(), lengths.data_ptr(), rows.data_ptr(), last.data_ptr(),
                None, out.data_ptr(), 16, 16, *shape, 0, *tail, 0, None, 0, None,
            )  # fmt: skip
        torch.cuda.synchronize()
        assert status == 0
        both.append(out)
    assert torch.equal(*both)


@pytest.mark.unit
def test_the_flag_reaches_the_device_config() -> None:
    from ayaka.configs.device import DeviceConfig
    from ayaka.entrypoints.cli._flags import build_parser

    assert build_parser().parse_args(["run", "m"]).share_prefix_reads is False
    assert build_parser().parse_args(["run", "m", "--share-prefix-reads"]).share_prefix_reads
    assert DeviceConfig().share_prefix_reads is False
    with pytest.raises(TypeError, match="share_prefix_reads"):
        DeviceConfig(share_prefix_reads=1)  # type: ignore[arg-type]


@pytest.mark.unit
def test_what_cannot_share_reads_is_refused() -> None:
    from types import SimpleNamespace

    from ayaka.configs.device import DeviceConfig
    from ayaka.core.errors import BackendError, UnsupportedFeatureError
    from ayaka.engine._plan_helpers import reject_shared_prefix_reads
    from ayaka.kvcache.storage.spec import KVGroup, KVSpec
    from ayaka.utils.dtypes import DType

    def check(*, wanted: bool, codec: str, available: bool | None) -> None:
        ops = SimpleNamespace(attention=SimpleNamespace())
        if available is not None:
            ops.attention.shares_prefixes = lambda: available
        model: Any = SimpleNamespace(ops=ops, config=SimpleNamespace(architecture="Some"))
        config: Any = SimpleNamespace(
            device=DeviceConfig(share_prefix_reads=wanted), cache=SimpleNamespace(kv_dtype=codec)
        )
        spec = KVSpec(1, 4, 128, 16, DType.BF16, KVLayoutKind.NHD, codec=codec)
        reject_shared_prefix_reads(model, config, (KVGroup(layer_ids=(0,), spec=spec),))

    check(wanted=True, codec=RAW_CODEC, available=True)
    check(wanted=False, codec="sealkv_k4v4", available=None)
    with pytest.raises(UnsupportedFeatureError, match="share_prefix_reads"):
        check(wanted=True, codec="sealkv_k4v4", available=True)
    for available in (None, False):
        with pytest.raises(BackendError, match="share_prefix_reads"):
            check(wanted=True, codec=RAW_CODEC, available=available)
