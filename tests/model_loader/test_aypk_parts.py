"""A pack that several threads read in parts gives the model that whole entries give."""

from __future__ import annotations

import os
import threading
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.configs.device import DeviceConfig  # noqa: E402
from ayaka.configs.model_source import ModelSourceConfig  # noqa: E402
from ayaka.core.errors import ModelLoadError  # noqa: E402
from ayaka.layers.ffn.moe import MoEBlock  # noqa: E402
from ayaka.model_loader import aypk_parts, loader  # noqa: E402
from ayaka.model_loader.aypk_parts import (  # noqa: E402
    copy_in_parts,
    reader_count,
    split_entries,
)
from ayaka.model_loader.aypk_targets import PackCopy  # noqa: E402
from ayaka.model_loader.loader import load_model  # noqa: E402
from ayaka.model_loader.packer import load_model_from_aypk, pack_checkpoint  # noqa: E402
from ayaka.model_loader.stream import for_each_with_buffer, read_bytes  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402
from ayaka.utils.shard_file import ShardFile  # noqa: E402
from ayaka.weights.aypk import AypkFile, AypkTensorEntry, write_aypk  # noqa: E402
from placement_support import write_random_checkpoint  # noqa: E402
from tiny_model import write_tiny_gpt2  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path


def _entry(shape: tuple[int, ...], *, dtype: DType = DType.BF16, name: str = "w") -> Any:
    count = 1
    for dim in shape:
        count *= dim
    return AypkTensorEntry(name, dtype, shape, 0, 4096, count * dtype.bits // 8, 0)


@pytest.mark.unit
def test_parts_are_whole_rows_and_cover_every_entry_once() -> None:
    entries = [_entry(shape) for shape in ((7, 100), (), (0, 5), (3,), (2, 50, 10), (1000, 1))]
    parts = split_entries(entries, limit=450)
    for index, entry in enumerate(entries):
        own = [part for part in parts if part.index == index]
        end = 0
        for part in own:
            assert part.start == end
            row_bytes = entry.nbytes // (entry.shape[0] if entry.shape else 1)
            assert part.start == part.first * row_bytes
            assert part.nbytes % row_bytes == 0
            assert part.nbytes <= max(450, row_bytes)
            end += part.nbytes
        assert end == entry.nbytes
    assert parts == sorted(parts, key=lambda part: (part.index, part.start))
    assert [part.nbytes for part in parts if part.index == 4] == [1000, 1000]  # a row is not cut


@pytest.mark.unit
def test_readers_are_as_many_as_the_host_has_room_for(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert reader_count(100, headroom=None) == 8
    assert reader_count(100, headroom=10_000) == 8
    assert reader_count(100, headroom=900) == 4
    assert reader_count(100, headroom=100) == 1
    assert reader_count(0, headroom=0) == 1
    with pytest.raises(ModelLoadError, match="RAM left"):
        reader_count(101, headroom=100)


def _write(path: Path, tensors: dict[str, Any]) -> None:
    write_aypk(
        path,
        [
            (name, DType.UINT8, tuple(t.shape), 0, memoryview(t.reshape(-1).numpy()))
            for name, t in tensors.items()
        ],
        source_sha256=bytes(32),
        fsync=False,
    )


def _read(path: Path, *, verify: bool = True, direct: bool = False) -> dict[str, Any]:
    with AypkFile(path) as packed:
        entries = sorted(packed.tensors.values(), key=lambda entry: entry.offset)
    found = {e.name: torch.zeros(e.shape, dtype=torch.uint8) for e in entries}
    copies = [PackCopy(entry, found[entry.name]) for entry in entries]
    with ShardFile(path, direct=direct) as file:
        copy_in_parts(file, copies, verify=verify, direct=direct, path=path)
    return found


@pytest.mark.unit
@pytest.mark.parametrize("direct", [False, True])
def test_a_changed_byte_in_any_part_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct: bool
) -> None:
    monkeypatch.setattr(aypk_parts, "STRIPE_BYTES", 5000)
    path = tmp_path / "file.ayaka"
    tensors = {
        "small": torch.randint(0, 255, (3, 7), dtype=torch.uint8),
        "large": torch.randint(0, 255, (40, 600), dtype=torch.uint8),
    }
    _write(path, tensors)
    for name, value in _read(path, direct=direct).items():
        assert torch.equal(value, tensors[name])
    with AypkFile(path) as packed:
        entry = packed.tensors["large"]
    for at in (0, 4999, 11_111, entry.nbytes - 1):  # in the first, second, a middle, the last
        for restore in (False, True):
            with path.open("r+b") as handle:
                handle.seek(entry.offset + at)
                byte = handle.read(1)[0]
                handle.seek(entry.offset + at)
                handle.write(bytes([byte ^ 1]))
            if not restore:
                with pytest.raises(ModelLoadError, match="bytes of large do not match"):
                    _read(path, direct=direct)
                _read(path, verify=False, direct=direct)


@pytest.mark.unit
def test_two_threads_read_one_tensor_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each read waits for a second one, which only comes if the tensor is shared."""
    monkeypatch.setattr(aypk_parts, "STRIPE_BYTES", 1000)
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    both = threading.Barrier(2, timeout=20)

    def together(*args: Any) -> Any:
        both.wait()
        return read_bytes(*args)

    monkeypatch.setattr(aypk_parts, "read_bytes", together)
    tensor = torch.randint(0, 255, (8, 1000), dtype=torch.uint8)
    _write(tmp_path / "one.ayaka", {"only": tensor})
    assert torch.equal(_read(tmp_path / "one.ayaka")["only"], tensor)


@pytest.mark.unit
@pytest.mark.parametrize("defect", ["missing", "gap", "overlap"])
def test_parts_that_do_not_cover_an_entry_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """Also without checksums: missing, gapped or overlapping parts must fail before finish()."""

    def wrong(entries: Any, *, limit: int) -> Any:
        parts = split_entries(entries, limit=limit)
        if defect == "missing":
            return parts[:-1]
        return [parts[0], parts[0], *parts[2:]] if defect == "gap" else [*parts, parts[1]]

    finished: list[str] = []

    class TrackingCopy(PackCopy):
        def finish(self) -> None:
            finished.append(self.entry.name)

    monkeypatch.setattr(aypk_parts, "STRIPE_BYTES", 1000)
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    monkeypatch.setattr(aypk_parts, "split_entries", wrong)
    path = tmp_path / "one.ayaka"
    _write(path, {"only": torch.zeros((4, 1000), dtype=torch.uint8)})
    with AypkFile(path) as packed:
        entry = packed.tensors["only"]
    target = torch.zeros(entry.shape, dtype=torch.uint8)
    with (
        ShardFile(path, direct=False) as file,
        pytest.raises(ModelLoadError, match="cover it exactly once"),
    ):
        copy_in_parts(file, [TrackingCopy(entry, target)], verify=False, direct=False, path=path)
    assert finished == []


@pytest.mark.unit
def test_zero_down_scale_alone_is_refused_in_shared_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All-zero down_scale must still be rejected even when gate_up_scale is non-zero."""
    from test_expert_slabs import _write_fp8

    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    directory = _write_fp8(tmp_path / "ckpt").model
    path = pack_checkpoint(
        directory, compute_dtype=DType.FP32, fsync=False, offload_experts=False
    ).output_path
    with AypkFile(path) as packed:
        spec = packed.metadata["expert_slab_spec"]
        down_at = spec["down_scale_at"]
        entries: list[Any] = []
        for entry in packed.tensors.values():
            payload = bytearray(packed.read(entry.name))
            if entry.name == "layers.1.mlp.experts.__slab__":
                for row in range(0, entry.nbytes, spec["slab_bytes"]):
                    payload[row + down_at : row + down_at + 4] = bytes(4)
            entries.append((entry.name, entry.dtype, entry.shape, entry.layout, bytes(payload)))
        metadata, key = dict(packed.metadata), packed.source_sha256
    write_aypk(path, entries, source_sha256=key, metadata=metadata, fsync=False)
    monkeypatch.setattr(
        loader,
        "load_model_from_aypk",
        partial(load_model_from_aypk, share_entries=True),
    )
    with pytest.raises(ModelLoadError, match=r"every scale of layers\.1\.mlp"):
        load_model(ModelSourceConfig(directory, offline=True, pack_cache="require"), DeviceConfig())


@pytest.mark.unit
def test_a_row_larger_than_a_stripe_gets_buffers_of_its_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The buffers are all the memory that reading takes, whatever the largest expert is."""
    taken: list[tuple[int, int]] = []

    def spy(items: Any, work: Any, *, buffer_bytes: int, max_workers: int, **options: Any) -> Any:
        taken.append((buffer_bytes, max_workers))

        def checked(part: Any, buffer: Any) -> None:
            assert part.nbytes <= buffer.numel()
            work(part, buffer)

        return for_each_with_buffer(
            items, checked, buffer_bytes=buffer_bytes, max_workers=max_workers, **options
        )

    monkeypatch.setattr(aypk_parts, "for_each_with_buffer", spy)
    monkeypatch.setattr(aypk_parts, "STRIPE_BYTES", 1000)
    monkeypatch.setattr(aypk_parts, "host_headroom_bytes", lambda: 30_000)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    tensors = {"experts": torch.randint(0, 255, (4, 5000), dtype=torch.uint8)}
    _write(tmp_path / "wide.ayaka", tensors)
    assert torch.equal(_read(tmp_path / "wide.ayaka")["experts"], tensors["experts"])
    assert taken == [(5000, 3)]
    monkeypatch.setattr(aypk_parts, "host_headroom_bytes", lambda: 4999)
    with pytest.raises(ModelLoadError, match="RAM left"):
        _read(tmp_path / "wide.ayaka")


def _tensors(model: Any) -> dict[str, Any]:
    found = {name: p for name, p in model.named_parameters() if p.numel()}
    for name, module in model.named_modules():
        if isinstance(module, MoEBlock):
            gate_up, down = module.experts.stacked()
            found |= {f"{name}.gate_up": gate_up, f"{name}.down": down}
    return found


def _check_same_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: DeviceConfig, kind: str
) -> None:
    monkeypatch.setenv("AYAKA_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(aypk_parts, "STRIPE_BYTES", 3000)
    if kind == "gpt2":
        directory = write_tiny_gpt2(tmp_path / "ckpt").directory
    else:
        directory = write_random_checkpoint(tmp_path / "ckpt", kind, dtype=torch.bfloat16)
    pack_checkpoint(directory, compute_dtype=device.dtype, fsync=False)
    shared: list[bool] = []

    def in_parts(*args: Any, **options: Any) -> Any:
        shared.append(True)
        return load_model_from_aypk(*args, share_entries=True, **options)

    for verify in ("auto", "header", "full"):
        for residency in ("resident", "auto"):
            source = ModelSourceConfig(
                str(directory), offline=True, pack_cache="require", pack_verify=cast("Any", verify)
            )
            load = partial(load_model, source, device, weight_residency=cast("Any", residency))
            expected = _tensors(load())
            with monkeypatch.context() as patch:
                patch.setattr(loader, "load_model_from_aypk", in_parts)
                found = _tensors(load())
            assert found.keys() == expected.keys()
            for name, value in expected.items():
                assert found[name].device == value.device
                assert torch.equal(found[name], value), name
    assert len(shared) == 6


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["gpt2", "qwen3_moe", "hybrid_moe"])
def test_the_model_is_the_one_that_whole_entries_give(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    _check_same_model(tmp_path, monkeypatch, DeviceConfig(), kind)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["gpt2", "hybrid_moe"])
def test_the_model_on_the_gpu_is_the_one_that_whole_entries_give(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = DeviceConfig(device="cuda", dtype=DType.BF16, backends=("torch",))
    _check_same_model(tmp_path, monkeypatch, device, kind)
