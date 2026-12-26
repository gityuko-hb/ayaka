"""The rates a placement relies on, taken from short runs instead of a data sheet."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.engine.hardware_probe import measure_hardware  # noqa: E402

pytestmark = pytest.mark.unit


def test_every_rate_is_measured_and_positive() -> None:
    matrix = torch.ones((512, 256), dtype=torch.float32)
    staged = torch.zeros(2**20, dtype=torch.uint8)
    profile = measure_hardware(matrix, staged, "cpu", repeats=2)
    rates = (
        profile.pcie_bytes_per_second,
        profile.host_bytes_per_second,
        profile.shared_bytes_per_second,
        profile.cpu_flops_per_second,
    )
    assert all(rate > 0 for rate in rates)


def test_the_number_of_runs_is_checked() -> None:
    with pytest.raises(ValueError, match="repeats"):
        measure_hardware(torch.ones((2, 2)), torch.zeros(4, dtype=torch.uint8), "cpu", repeats=0)
