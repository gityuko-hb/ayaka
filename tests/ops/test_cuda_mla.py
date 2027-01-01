"""Latent attention of the ``cuda`` backend against the same attention in FP64."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any, NamedTuple

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.core.types import ForwardMode  # noqa: E402
from ayaka.ops.backend import OpsBackend, load_backend  # noqa: E402
from ayaka.ops.kvcache import FP8_E4M3_CODEC, RAW_CODEC, LatentKVBuffers  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402

pytestmark = pytest.mark.gpu

SCALE = (128 + 64) ** -0.5
#: Rows and cached tokens of each request.
DECODE = ((1, 300), (1, 1), (1, 0), (1, 17), (1, 1000))
RAGGED = ((40, 90), (1, 70), (3, 300), (2, 2))


@pytest.fixture(autouse=True)
def _needs_the_kernels() -> None:
    from ayaka.ops.backends.cuda import kernels

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    lib = kernels._load_library()
    if lib is None or not hasattr(lib, "ayaka_mla_attention"):
        pytest.skip("native library has no latent attention")


def _native(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail where a step would leave the native kernels for the reference code."""
    from ayaka.ops.backends.torch import mla as reference

    def refuse(*_: Any, **__: Any) -> Any:
        raise AssertionError("the reference code ran")

    monkeypatch.setattr(reference, "attend_mla_paged", refuse)
    monkeypatch.setattr(reference, "store_latent", refuse)


def _ops(dtype: DType = DType.BF16, *, graph: bool = False) -> OpsBackend:
    ops = load_backend(["cuda", "torch"], device="cuda", dtype=dtype, cuda_graph=graph)
    assert ops.providers["mla"] == "cuda"
    return ops


class Step(NamedTuple):
    q_nope: Any
    q_pe: Any
    buffers: LatentKVBuffers
    rows: Any
    lengths: Any
    table: Any

    def plan(self, ops: OpsBackend, mode: ForwardMode) -> Any:
        return ops.attention.plan(
            mode, self.rows, self.lengths, self.table, self.buffers.block_size
        )

    def expected(self) -> Any:
        """One request after the other; a row sees the tokens up to its own."""
        buffers, size = self.buffers, self.buffers.block_size
        out = torch.zeros_like(self.q_nope, dtype=torch.float64)
        first = 0
        for request, (count, length) in enumerate(
            zip(self.rows.tolist(), self.lengths.tolist(), strict=True)
        ):
            rows = slice(first, first + count)
            first += count
            if not length:
                continue
            used = self.table[request, : -(-length // size)].long()
            ckv, kpe = (
                cache[used].flatten(0, 1)[:length].float().double() * factor
                for cache, factor in (
                    (buffers.ckv, buffers.ckv_scale),
                    (buffers.kpe, buffers.kpe_scale),
                )
            )
            scores = self.q_nope[rows].double() @ ckv.T + self.q_pe[rows].double() @ kpe.T
            seen = torch.ones(count, length, dtype=torch.bool, device="cuda").tril(length - count)
            scores = (scores * SCALE).masked_fill(~seen[:, None], -torch.inf)
            out[rows] = scores.softmax(-1) @ ckv
        return out


def _step(
    requests: tuple[tuple[int, int], ...],
    *,
    heads: int = 16,
    fp8: bool = False,
    dtype: Any = torch.bfloat16,
    block_size: int = 16,
    channels: tuple[int, int] = (512, 64),
) -> Step:
    torch.manual_seed(heads + len(requests))
    counts, lengths = zip(*requests, strict=True)
    width = max(1, -(-max(lengths) // block_size))
    blocks = len(requests) * width + 1
    stored = torch.float8_e4m3fn if fp8 else dtype
    table = torch.randperm(blocks - 1, device="cuda").int() + 1
    q_nope, q_pe = (
        torch.randn(sum(counts), heads, n, dtype=dtype, device="cuda") for n in channels
    )
    ckv, kpe = (
        torch.randn(blocks, block_size, n, device="cuda").mul(0.5).to(stored) for n in channels
    )
    buffers = LatentKVBuffers(
        ckv=ckv,
        kpe=kpe,
        codec=FP8_E4M3_CODEC if fp8 else RAW_CODEC,
        ckv_scale=0.8 if fp8 else 1.0,
        kpe_scale=1.3 if fp8 else 1.0,
    )
    return Step(
        q_nope,
        q_pe,
        buffers,
        torch.tensor(counts, dtype=torch.int32, device="cuda"),
        torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        table.view(len(requests), width),
    )


@pytest.mark.parametrize("heads", [3, 12, 16, 32, 128])
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.PREFILL])
def test_steps_of_every_kind(
    monkeypatch: pytest.MonkeyPatch, heads: int, fp8: bool, mode: ForwardMode
) -> None:
    _native(monkeypatch)
    ops = _ops()
    step = _step(DECODE if mode is ForwardMode.DECODE else RAGGED, heads=heads, fp8=fp8)
    out = torch.full_like(step.q_nope, 7.0)
    ops.mla.attend_mla(step.q_nope, step.q_pe, step.buffers, step.plan(ops, mode), out, scale=SCALE)
    torch.testing.assert_close(out.double(), step.expected(), atol=1.2e-2, rtol=0)


@pytest.mark.parametrize(("dtype", "block_size"), [(torch.float16, 16), (torch.bfloat16, 64)])
def test_a_long_prefill_in_other_types_and_blocks(
    monkeypatch: pytest.MonkeyPatch, dtype: Any, block_size: int
) -> None:
    _native(monkeypatch)
    ops = _ops(DType.FP16 if dtype == torch.float16 else DType.BF16)
    step = _step(((700, 700), (30, 650)), dtype=dtype, block_size=block_size)
    out = torch.empty_like(step.q_nope)
    meta = step.plan(ops, ForwardMode.PREFILL)
    ops.mla.attend_mla(step.q_nope, step.q_pe, step.buffers, meta, out, scale=SCALE)
    torch.testing.assert_close(out.double(), step.expected(), atol=1.2e-2, rtol=0)


@pytest.mark.parametrize("splits", [1, 2, 8, 32])
@pytest.mark.parametrize("tile", [16, 32])
def test_any_way_to_share_the_work(splits: int, tile: int) -> None:
    from ayaka.ops.backends.cuda import kernels

    step = _step(DECODE)
    meta = step.plan(_ops(), ForwardMode.DECODE)
    out = torch.full_like(step.q_nope, 7.0)
    assert kernels.mla_attention(
        step.q_nope,
        step.q_pe,
        step.buffers.ckv,
        step.buffers.kpe,
        meta.block_table,
        meta.kv_lengths,
        meta.request_of_row,
        meta.positions,
        out,
        is_fp8=False,
        scale=SCALE,
        splits=splits,
        tile_vectors=tile,
    )
    torch.testing.assert_close(out.double(), step.expected(), atol=1.2e-2, rtol=0)


@pytest.mark.parametrize("fp8", [False, True])
def test_a_graph_with_spare_rows_gives_the_bits_of_an_eager_step(
    monkeypatch: pytest.MonkeyPatch, fp8: bool
) -> None:
    _native(monkeypatch)
    ops = _ops(graph=True)
    step = _step(((1, 900), (1, 33), (1, 4000)), fp8=fp8)
    eager = torch.empty_like(step.q_nope)
    meta = step.plan(ops, ForwardMode.DECODE)
    ops.mla.attend_mla(step.q_nope, step.q_pe, step.buffers, meta, eager, scale=SCALE)
    torch.testing.assert_close(eager.double(), step.expected(), atol=1.2e-2, rtol=0)

    spare = ops.attention.graph_metadata(8, step.table.shape[1], 16, torch.device("cuda"))
    q_nope, q_pe = (torch.zeros(8, 16, n, dtype=torch.bfloat16, device="cuda") for n in (512, 64))
    first, second = (torch.empty_like(q_nope) for _ in range(2))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for out in (first, second):  # two layers that share scratch memory
            ops.mla.attend_mla(q_nope, q_pe, step.buffers, spare, out, scale=SCALE)
    for used in (3, 1):
        lengths = torch.zeros(8, dtype=torch.int32)
        table = torch.zeros(8, step.table.shape[1], dtype=torch.int32)
        lengths[:used], table[:used] = step.lengths[:used].cpu(), step.table[:used].cpu()
        q_nope.zero_()
        q_pe.zero_()
        q_nope[:used], q_pe[:used] = step.q_nope[:used], step.q_pe[:used]
        ops.attention.update_graph_metadata(spare, lengths, table)
        graph.replay()
        torch.cuda.synchronize()
        for out in (first, second):
            assert torch.equal(out[:used], eager[:used])
            assert not bool(out[used:].any())


@pytest.mark.parametrize("fp8", [False, True])
def test_rows_are_stored_like_the_reference_stores_them(
    monkeypatch: pytest.MonkeyPatch, fp8: bool
) -> None:
    from ayaka.ops.backends.torch import mla as reference

    step = _step(RAGGED, fp8=fp8)
    ops = _ops()
    meta = step.plan(ops, ForwardMode.PREFILL)
    rows = int(step.rows.sum())
    ckv, kpe = (torch.randn(rows, n, dtype=torch.bfloat16, device="cuda") for n in (512, 64))
    ckv[0, :8] = torch.tensor([0.0, -0.0, 1e-4, -3e-3, 500.0, -1e4, 447.9, 1.06])
    expected = step.buffers._replace(ckv=step.buffers.ckv.clone(), kpe=step.buffers.kpe.clone())
    reference.store_latent(ckv, kpe, expected, meta)
    _native(monkeypatch)
    ops.mla.store_latent(ckv, kpe, step.buffers, meta)
    for stored, wanted in zip(step.buffers[:2], expected[:2], strict=True):
        assert torch.equal(stored.view(torch.uint8), wanted.view(torch.uint8))


@pytest.mark.parametrize("channels", [(512, 32), (256, 64)])
@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.PREFILL])
def test_other_widths_run_the_reference_code(channels: tuple[int, int], mode: ForwardMode) -> None:
    ops = _ops()
    step = _step(DECODE if mode is ForwardMode.DECODE else RAGGED, channels=channels)
    meta = step.plan(ops, mode)
    out = torch.empty_like(step.q_nope)
    ops.mla.attend_mla(step.q_nope, step.q_pe, step.buffers, meta, out, scale=SCALE)
    torch.testing.assert_close(out.double(), step.expected(), atol=1.2e-2, rtol=0)
    rows = int(step.rows.sum())
    ckv, kpe = (torch.randn(rows, n, dtype=torch.bfloat16, device="cuda") for n in channels)
    ops.mla.store_latent(ckv, kpe, step.buffers, meta)
    block, offset = divmod(int(meta.slot_mapping[0]), 16)
    assert torch.equal(step.buffers.ckv[block, offset], ckv[0])


def test_a_batch_keeps_its_splits_in_a_larger_graph() -> None:
    from ayaka.ops.backends.cuda import kernels

    splits = [
        kernels.mla_splits(torch.empty(rows, 16, 512, device="cuda")) for rows in (1, 8, 9, 64, 65)
    ]
    assert splits[0] == splits[1] > splits[2] == splits[3] > splits[4] == 1


def test_the_tile_for_warpgroups_gives_the_same() -> None:
    """SM 9.0 reads the tokens in another order, in tiles of its own. Every GPU can run them."""
    from ayaka.ops.backends.cuda import kernels

    if not hasattr(kernels._require_lib(), "ayaka_mla_attention_ex"):
        pytest.skip("native library has no tile for warpgroups")
    result = subprocess.run(  # noqa: S603 - this file, with the setting that is read once
        [
            *(sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "gpu"),
            *(__file__, "-k", "not warpgroups"),
        ],
        env={**os.environ, "AYAKA_CUDA_WGMMA": "always"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-2000:]
    assert " passed" in result.stdout
