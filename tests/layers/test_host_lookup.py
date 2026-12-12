"""The same IDs must select identical rows from RAM, a mapping and a resident table."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

torch: Any = pytest.importorskip("torch")

from ayaka.layers.embedding.host import HostLookupTable  # noqa: E402


def _tables(tmp_path: Path, weight: Any) -> tuple[HostLookupTable, HostLookupTable]:
    path = tmp_path / "table.bin"
    path.write_bytes(weight.view(torch.uint8).numpy().tobytes())
    mapped = HostLookupTable.from_file(
        path, rows=weight.size(0), width=weight.size(1), dtype=weight.dtype
    )
    return HostLookupTable(weight), mapped


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_shapes_order_and_exact_values(tmp_path: Path, dtype: Any, index_dtype: Any) -> None:
    weight = torch.randn(31, 7, generator=torch.Generator().manual_seed(2)).to(dtype)
    for table in _tables(tmp_path, weight):
        assert table.nbytes == weight.nbytes
        for ids in (
            torch.tensor(7, dtype=index_dtype),
            torch.empty(2, 0, 3, dtype=index_dtype),
            torch.tensor([[30, 2, 2], [0, 1, 30]], dtype=index_dtype).t(),
        ):
            actual = table.lookup(ids)
            assert torch.equal(actual, weight[ids.long()])
            assert actual.dtype == dtype
            actual.zero_()
            assert torch.equal(table.lookup(ids), weight[ids.long()])


@pytest.mark.unit
def test_concurrent_readers_keep_their_own_rows(tmp_path: Path) -> None:
    weight = torch.arange(512, dtype=torch.float32).reshape(64, 8)
    ids = [torch.tensor([i, 63 - i, i]) for i in range(32)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        for table in _tables(tmp_path, weight):
            outputs = list(executor.map(table.lookup, ids))
            assert torch.equal(torch.stack(outputs), weight[torch.stack(ids)])


@pytest.mark.unit
def test_rejects_malformed_table_and_out_of_range_ids(tmp_path: Path) -> None:
    path = tmp_path / "bad.bin"
    for size in (31, 33):
        path.write_bytes(bytes(size))
        with pytest.raises(ValueError, match="expected 32 bytes"):
            HostLookupTable.from_file(path, rows=2, width=4, dtype=torch.float32)
    with pytest.raises(ValueError, match="contiguous"):
        HostLookupTable(torch.zeros(3, 4).t())
    with pytest.raises(ValueError, match="FP32"):
        HostLookupTable(torch.ones(2, 4, dtype=torch.int8))
    table = HostLookupTable(torch.zeros(2, 4))
    with pytest.raises(ValueError, match="int32"):
        table.lookup(torch.tensor([0.5]))
    for index in (-1, 2):
        with pytest.raises(IndexError):
            table.lookup(torch.tensor([0, index]))


@pytest.mark.gpu
def test_concurrent_uploads_preserve_every_row(tmp_path: Path) -> None:
    weight = torch.randn(4096, 64, generator=torch.Generator().manual_seed(17)).bfloat16()
    resident = weight.cuda()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    inputs = [torch.arange(i, i + 512) % 4096 for i in range(0, 4096, 128)]
    for table in _tables(tmp_path, weight):
        outputs = []
        for i, ids in enumerate(inputs):
            with torch.cuda.stream(streams[i % 2]):
                source = ids.cuda() if i % 2 else ids
                outputs.append(table.lookup(source, device="cuda"))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        assert torch.equal(torch.stack(outputs), resident[torch.stack(inputs).cuda()])
