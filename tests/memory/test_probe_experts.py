"""Expert transfer probe controls, with CUDA measurements on the target machine."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from ayaka.core.errors import CapabilityError

if TYPE_CHECKING:
    from types import ModuleType


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    return importlib.import_module("benchmarks.memory.probe_experts")


@pytest.mark.unit
def test_cpu_only_has_no_transfer_results(
    probe: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(probe, "machine", lambda: {})
    out = tmp_path / "cpu.json"
    probe.main(
        [
            "--cpu-only",
            "--hidden",
            "8",
            "--inner",
            "4",
            "--steps",
            "2",
            "--repeats",
            "3",
            "--out",
            str(out),
        ]
    )
    result = json.loads(out.read_text())
    assert result["cpu"]["weight_bytes"] == 3 * 8 * 4 * 4
    assert len(result["cpu"]["us"]["runs"]) == 3
    assert "uploads" not in result
    assert "router" not in result


@pytest.mark.unit
def test_missing_cuda_is_an_error(probe: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="2"):
        probe.main([])


@pytest.mark.unit
def test_bounded_sweep_stops_at_first_pin_failure(
    probe: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    mib = 1 << 20
    monkeypatch.setattr(probe, "host_available_bytes", lambda: 1024 * mib)
    monkeypatch.setattr(
        probe,
        "cgroup_memory",
        lambda: SimpleNamespace(limit_bytes=512 * mib, current_bytes=128 * mib),
    )
    allocations: list[int] = []

    def allocate(size: int, dtype: object, *, pinned: bool) -> tuple[object, bool]:
        assert pinned
        allocations.append(size)
        if len(allocations) == 2:
            raise CapabilityError("pinned_host_memory", detail="full", remedy="reduce size")
        return SimpleNamespace(zero_=lambda: None), True

    monkeypatch.setattr(probe, "empty_host_tensor", allocate)
    result = probe._pin_sweep(512 * mib)
    assert allocations == [64 * mib, 32 * mib]
    assert result["pinned_bytes"] == 64 * mib
    assert result["error"]
    monkeypatch.setattr(probe, "host_available_bytes", lambda: None)
    assert probe._pin_budget(512 * mib) == 0


@pytest.mark.gpu
def test_graph_barrier_and_sub_mib_upload(probe: ModuleType) -> None:
    upload = probe._upload(200_000, 2, 3)
    assert upload["bytes"] == 200_000
    for mode in ("pinned", "pageable"):
        assert min(upload[mode + "_GB_s"]["runs"]) > 0
    result = probe._barrier(8, 2, 3)
    assert result["incremental_us"]["runs"] == [
        r - c
        for r, c in zip(result["with_read_us"]["runs"], result["control_us"]["runs"], strict=True)
    ]
