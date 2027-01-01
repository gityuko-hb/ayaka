"""Attention of steps with several rows per request on Tensor Cores, against a plain softmax."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import KVLayoutKind  # noqa: E402

pytestmark = pytest.mark.gpu

#: Rows and cached tokens of each request.
STEPS = {
    "one-row": (((1, 5),)),
    "verify": ((5, 300), (4, 64), (1, 33)),
    "one-tile-many-requests": ((1, 40), (2, 17), (1, 1), (3, 200), (1, 16)),
    "odd-tile": ((17, 100),),
    "mixed": ((300, 411), (1, 70), (1, 1000)),
    "nothing-cached": ((4, 64), (3, 0), (2, 40)),
}


def _kernels() -> Any:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from ayaka.ops.backends.cuda import kernels

    if not kernels.is_available() or not hasattr(
        kernels._require_lib(),  # pyright: ignore[reportPrivateUsage]
        "ayaka_paged_ragged_attention_ex",
    ):
        pytest.skip("ayaka_cuda_kernels without the tiled ragged attention")
    return kernels


@dataclass
class Step:
    q: Any
    keys: Any
    values: Any
    table: Any
    lengths: Any
    request_of_row: Any
    positions: Any
    options: dict[str, Any]

    def run(self, kernels: Any, out: Any) -> None:
        kernels.paged_ragged_attention(
            self.q,
            self.keys,
            self.values,
            self.table,
            self.lengths,
            self.request_of_row,
            self.positions,
            out,
            **self.options,
        )

    def expected(self) -> Any:
        """The same attention, one row at a time, in FP32."""
        options = self.options
        bs = options["block_size"]
        nhd = options["layout"] is KVLayoutKind.NHD
        scales = (options["k_scale"], options["v_scale"]) if options["is_fp8"] else (1.0, 1.0)
        keys, values = (
            (cache if nhd else cache.transpose(1, 2)).float() * scale
            for cache, scale in zip((self.keys, self.values), scales, strict=True)
        )
        heads, group = self.q.shape[1], self.q.shape[1] // keys.shape[2]
        out = torch.zeros(self.q.shape, device="cuda")
        for row in range(self.q.shape[0]):
            request = int(self.request_of_row[row])
            last = min(int(self.positions[row]), int(self.lengths[request]) - 1)
            if last < 0:
                continue
            window = options["window"]
            first = 0 if window is None else max(0, last - window + 1)
            tokens = torch.arange(first, last + 1, device="cuda")
            blocks = self.table[request].long()[tokens // bs]
            k, v = (
                cache[blocks, tokens % bs].repeat_interleave(group, dim=1)
                for cache in (keys, values)
            )
            scores = torch.einsum("hd,thd->ht", self.q[row].float(), k) * options["scale"]
            if options["sinks"] is not None:
                scores = torch.cat((scores, options["sinks"][:, None]), dim=1)
            weights = scores.softmax(dim=1)[:, : len(tokens)]
            out[row] = torch.einsum("ht,thd->hd", weights, v)
        assert out.shape[1] == heads
        return out


def _step(
    requests: tuple[tuple[int, int], ...],
    *,
    heads: int = 8,
    kv_heads: int = 2,
    dim: int = 128,
    dtype: Any = None,
    fp8: bool = False,
    layout: KVLayoutKind = KVLayoutKind.NHD,
    window: int | None = None,
    sinks: bool = False,
    block_size: int = 16,
    padding: int = 0,
    poison: bool = False,
) -> Step:
    dtype = dtype or torch.bfloat16
    generator = torch.Generator("cuda").manual_seed(5)

    def normal(*shape: int, to: Any = dtype) -> Any:
        return torch.randn(shape, device="cuda", generator=generator).to(to)

    per_request = max(-(-length // block_size) for _, length in requests) or 1
    blocks = len(requests) * per_request + 1
    inner = (block_size, kv_heads) if layout is KVLayoutKind.NHD else (kv_heads, block_size)
    store = torch.float8_e4m3fn if fp8 else dtype
    keys, values = (normal(blocks, *inner, dim, to=store) for _ in range(2))
    order = 1 + torch.randperm(blocks - 1, device="cuda", generator=generator).to(torch.int32)
    table = order.view(len(requests), per_request).contiguous()
    if poison:  # what lies behind the last cached token must not reach the output
        for request, (_, length) in enumerate(requests):
            for token in range(length, per_request * block_size):
                block, offset = int(table[request, token // block_size]), token % block_size
                at = (block, offset) if layout is KVLayoutKind.NHD else (block, slice(None), offset)
                keys[at] = values[at] = float("nan")
    rows = [
        (request, max(length - count + i, 0))
        for request, (count, length) in enumerate(requests)
        for i in range(count)
    ] + [(0, 0)] * padding
    return Step(
        q=normal(len(rows), heads, dim),
        keys=keys,
        values=values,
        table=table,
        lengths=torch.tensor([length for _, length in requests], dtype=torch.int32, device="cuda"),
        request_of_row=torch.tensor([r for r, _ in rows], dtype=torch.int32, device="cuda"),
        positions=torch.tensor([p for _, p in rows], dtype=torch.int32, device="cuda"),
        options={
            "block_size": block_size,
            "layout": layout,
            "is_fp8": fp8,
            "scale": dim**-0.5,
            "k_scale": 1.5,
            "v_scale": 0.7,
            "window": window,
            "sinks": normal(heads, to=torch.float32) if sinks else None,
        },
    )


def _check(kernels: Any, step: Step) -> Any:
    out = torch.full_like(step.q, float("nan"))
    step.run(kernels, out)
    torch.testing.assert_close(out.float(), step.expected(), rtol=1.2e-2, atol=1.2e-2)
    return out


@pytest.mark.parametrize("name", STEPS)
@pytest.mark.parametrize("dim", [64, 128, 192, 256])
@pytest.mark.parametrize("fp8", [False, True], ids=["raw", "fp8"])
def test_every_row_attends_to_its_own_tokens(name: str, dim: int, fp8: bool) -> None:
    _check(_kernels(), _step(STEPS[name], dim=dim, fp8=fp8, poison=not fp8))


@pytest.mark.parametrize(
    ("heads", "kv_heads"), [(4, 4), (8, 4), (32, 8), (28, 4), (32, 4), (32, 1), (6, 2)]
)
@pytest.mark.parametrize("name", ["verify", "mixed"])
def test_heads_that_share_keys(heads: int, kv_heads: int, name: str) -> None:
    _check(_kernels(), _step(STEPS[name], heads=heads, kv_heads=kv_heads, dim=64))


@pytest.mark.parametrize("name", ["verify", "mixed"])
@pytest.mark.parametrize("fp8", [False, True], ids=["raw", "fp8"])
@pytest.mark.parametrize("layout", [KVLayoutKind.NHD, KVLayoutKind.HND])
@pytest.mark.parametrize("block_size", [16, 48, 64])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_caches_windows_and_sinks(
    name: str, fp8: bool, layout: KVLayoutKind, block_size: int, dtype: str
) -> None:
    step = _step(
        STEPS[name],
        fp8=fp8,
        layout=layout,
        block_size=block_size,
        dtype=getattr(torch, dtype),
        window=37,
        sinks=True,
    )
    _check(_kernels(), step)


@pytest.mark.parametrize("block_size", [8, 24])
def test_other_block_sizes_keep_the_first_kernel(block_size: int) -> None:
    _check(_kernels(), _step(STEPS["verify"], block_size=block_size))


def test_a_row_does_not_depend_on_the_rows_next_to_it() -> None:
    """A long enough step is not split: every row adds the same numbers in the same order."""
    kernels = _kernels()
    step = _step(((900, 1200),), heads=32, kv_heads=8)
    whole = torch.empty_like(step.q)
    step.run(kernels, whole)
    step.q, step.request_of_row, step.positions = (
        tensor[5:].contiguous() for tensor in (step.q, step.request_of_row, step.positions)
    )
    part = torch.empty_like(step.q)
    step.run(kernels, part)
    assert torch.equal(part, whole[5:])


@pytest.mark.parametrize("requests", [((5, 700),), ((5, 300), (4, 64), (3, 0)), ((40, 2000),)])
def test_a_graph_replays_the_eager_step(requests: tuple[tuple[int, int], ...]) -> None:
    from ayaka.ops.backends.cuda import _workspaces

    kernels = _kernels()
    step = _step(requests, padding=3)
    eager, out = torch.empty_like(step.q), torch.empty_like(step.q)
    step.run(kernels, eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.run(kernels, out)
    for _ in range(12):
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out, eager)
        step.run(kernels, out)  # eager launches between replays use memory of their own
        assert torch.equal(out, eager)
    spaces = _workspaces._split_workspaces  # pyright: ignore[reportPrivateUsage]
    used = [space for (_, _, use), space in spaces.items() if use == "attention"]
    assert used
    counters = 4 * torch.cuda.get_device_properties(0).multi_processor_count
    assert all(not space[: counters * 4].any() for space in used)


def test_two_streams_do_not_share_memory() -> None:
    kernels = _kernels()
    steps = [_step(((5, 4000),), heads=32, kv_heads=8), _step(((9, 3000),), heads=32, kv_heads=8)]
    alone = [torch.empty_like(step.q) for step in steps]
    for step, out in zip(steps, alone, strict=True):
        step.run(kernels, out)
    torch.cuda.synchronize()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outs = [torch.empty_like(step.q) for step in steps]
    for _ in range(20):
        for step, stream, out in zip(steps, streams, outs, strict=True):
            with torch.cuda.stream(stream):
                step.run(kernels, out)
    for stream in streams:
        stream.synchronize()
    for out, expected in zip(outs, alone, strict=True):
        assert torch.equal(out, expected)


@pytest.mark.parametrize("fp8", [False, True], ids=["raw", "fp8"])
@pytest.mark.parametrize("window", [None, 24])
def test_a_mixed_step_sends_its_decode_rows_to_the_decode_kernel(
    fp8: bool, window: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ayaka.core.types import ForwardMode
    from ayaka.ops.backends.cuda import attention
    from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, KVBuffers

    kernels = _kernels()
    step = _step(((40, 90), (1, 70), (1, 300)), fp8=fp8, window=window, sinks=True)
    host = [torch.tensor(values, dtype=torch.int32) for values in ([40, 1, 1], [90, 70, 300])]
    rows, lengths = (tensor.cuda() for tensor in host)
    meta = attention.plan_with_mirrors(
        ForwardMode.MIXED, rows, lengths, step.table, 16, host_inputs=(*host, step.table.cpu())
    )
    assert torch.equal(meta.positions, step.positions)
    options = step.options
    buffers = KVBuffers(
        k=step.keys,
        v=step.values,
        layout=options["layout"],
        codec=FP8_E4M3_CODEC if fp8 else RAW_CODEC,
        k_scale=options["k_scale"] if fp8 else 1.0,
        v_scale=options["v_scale"] if fp8 else 1.0,
    )
    decoded: list[int] = []
    name = "paged_decode_segments" if kernels.has_decode_segments() else "paged_decode_splitkv"
    decode = getattr(kernels, name)

    def counted(q: Any, *args: Any, **kwargs: Any) -> Any:
        decoded.append(q.shape[0])
        return decode(q, *args, **kwargs)

    monkeypatch.setattr(attention, name, counted)
    out = torch.full_like(step.q, float("nan"))
    attention.attend(
        step.q, buffers, meta, out, scale=options["scale"], window=window, sinks=options["sinks"]
    )
    assert decoded == [2]
    torch.testing.assert_close(out.float(), step.expected(), rtol=1.2e-2, atol=1.2e-2)


@pytest.mark.parametrize(
    ("rows", "lengths", "dim", "gathers"),
    [
        ((600,), (900,), 128, False),  # a chunk after cached context
        ((600, 700), (600, 700), 128, False),
        ((4096,), (4096,), 128, False),
        ((4096,), (4096,), 64, True),
        ((8192,), (8192,), 128, True),
        ((8192,), (8200,), 128, False),
    ],
)
def test_only_long_fresh_prompts_gather_their_keys(
    rows: tuple[int, ...],
    lengths: tuple[int, ...],
    dim: int,
    gathers: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ayaka.core.types import ForwardMode
    from ayaka.ops.backends.cuda import attention
    from ayaka.ops.kvcache import RAW_CODEC, KVBuffers

    _kernels()
    step = _step(tuple(zip(rows, lengths, strict=True)), heads=2, kv_heads=1, dim=dim)
    counts, cached = (torch.tensor(values, dtype=torch.int32) for values in (rows, lengths))
    meta = attention.plan_with_mirrors(
        ForwardMode.PREFILL,
        counts.cuda(),
        cached.cuda(),
        step.table,
        16,
        host_inputs=(counts, cached, step.table.cpu()),
    )
    used: list[str] = []
    for name in ("prefill_sdpa", "paged_ragged_attention"):
        call = getattr(attention, name)

        def spy(*args: Any, _name: str = name, _call: Any = call, **named: Any) -> None:
            used.append(_name)
            _call(*args, **named)

        monkeypatch.setattr(attention, name, spy)
    buffers = KVBuffers(k=step.keys, v=step.values, layout=step.options["layout"], codec=RAW_CODEC)
    out = torch.empty_like(step.q)
    attention.attend(step.q, buffers, meta, out, scale=step.options["scale"])
    assert used == ["prefill_sdpa" if gathers else "paged_ragged_attention"]
    tiled = torch.empty_like(out)
    step.run(_kernels(), tiled)
    torch.testing.assert_close(out.float(), tiled.float(), rtol=1.2e-2, atol=1.2e-2)


@pytest.mark.parametrize("dim", [64, 128, 192, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_warpgroup_wide_tile_dimensions_and_partial_tails(dim: int, dtype: Any) -> None:
    """Wide 4-warp tiles (300/299/mixed rows, 8 Q / 2 KV heads) agree across all head dims."""
    kernels = _kernels()
    for requests in (((300, 300),), ((299, 299),), ((260, 420), (39, 90), (1, 300))):
        step = _step(requests, dtype=dtype, dim=dim, heads=8, kv_heads=2)
        _check(kernels, step)


def test_warpgroup_wide_tile_window_sinks_graph_streams_and_fp8() -> None:
    """Wide 4-warp tiles cover sliding window, sinks, CUDA graph replay, two streams, and FP8."""
    kernels = _kernels()
    step = _step(
        ((260, 380), (40, 120)),
        dtype=torch.bfloat16,
        dim=128,
        heads=8,
        kv_heads=2,
        window=64,
        sinks=True,
    )
    eager = _check(kernels, step)

    # CUDA graph replay + concurrent second stream
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    out_a = torch.empty_like(step.q)
    out_b = torch.empty_like(step.q)
    with torch.cuda.stream(stream_a):
        step.run(kernels, out_a)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream_a):
        step.run(kernels, out_a)
    out_a.zero_()
    with torch.cuda.stream(stream_a):
        graph.replay()
    with torch.cuda.stream(stream_b):
        step.run(kernels, out_b)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_a.float(), eager.float(), rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_b.float(), eager.float(), rtol=0.0, atol=0.0)

    # FP8 cache stays on the non-warpgroup path and remains accurate.
    fp8_step = _step(((300, 300),), dtype=torch.bfloat16, dim=128, heads=8, kv_heads=2, fp8=True)
    _check(kernels, fp8_step)


def test_the_layout_for_warpgroups_gives_the_same() -> None:
    """SM 9.0 reads keys from shared memory in another order. Every GPU can take that path."""
    _kernels()
    result = subprocess.run(  # noqa: S603 - this file, with the setting that is read once
        [
            *(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "gpu"),
            *(
                __file__,
                "-k",
                "own_tokens or share_keys or windows_and_sinks or warpgroup_wide_tile",
            ),
        ],
        env={**os.environ, "AYAKA_CUDA_WGMMA": "always"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:]
    assert " passed" in result.stdout
