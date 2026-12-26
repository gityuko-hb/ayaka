"""Allocator-aware budget and packed CUDA reload."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")

import torch

from ayaka.layers.quantization.checkpoint import (
    measure_cuda_load,
    quantize_checkpoint,
    reload_checkpoint,
)
from ayaka.memory.budget import WeightBudget

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.gpu
def test_fit_cuda_arena(tmp_path: Path) -> None:
    bias = torch.arange(9).bfloat16()
    weights = {"bias": bias, "tied": bias, "proj.weight": torch.randn(4, 128)}
    path = tmp_path / "cuda.pt"
    report = quantize_checkpoint(
        weights, path, quant="A4", budget=WeightBudget(512), fit_cuda_arena=True
    )
    assert report.resident_bytes == 282
    assert measure_cuda_load(path) == (512, 512)
    host = reload_checkpoint(path)
    cuda = reload_checkpoint(path, device="cuda")
    assert cuda["bias"] is cuda["tied"]
    for name, group in cuda.items():
        for t, ref in zip(group, host[name], strict=True):
            assert torch.equal(t.cpu(), ref)
            assert t.data_ptr() % 16 == 0
    with pytest.raises(ValueError, match="short by 1 bytes"):
        quantize_checkpoint(
            weights, tmp_path / "tiny.pt", quant="A4", budget=WeightBudget(511), fit_cuda_arena=True
        )
