"""Packed byte accounting, sensitivity solver and checkpoint reload."""

from __future__ import annotations

import itertools
import json
from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")

import torch

from ayaka.entrypoints.cli.command import main
from ayaka.layers.quantization.checkpoint import (
    quantize_checkpoint,
    read_quant_plan,
    reload_checkpoint,
)
from ayaka.memory.budget import WeightBudget
from ayaka.weights.quant_plan import (
    ModuleQuantRule,
    QuantChoice,
    QuantPlan,
    profile_format,
    quant_bytes,
    sensitivity,
    solve_quant_plan,
)

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def test_exact_solution_and_floor() -> None:
    choices = {
        str(i): tuple(
            QuantChoice(profile_format(bits), cost * (1 + i), loss * (4 - i))
            for bits, cost, loss in ((16, 17, 0.0), (8, 8, 1.0), (4, 6, 5.0), (3, 5, 10.0))
        )
        for i in range(4)
    }
    for budget in range(50, 171, 3):
        best = min(
            sum(x.loss for x in p)
            for p in itertools.product(*choices.values())
            if sum(x.nbytes for x in p) <= budget
        )
        plan = solve_quant_plan(choices, budget)
        assert (
            sum(
                next(x.loss for x in group if x.recipe == plan.format_for(name))
                for name, group in choices.items()
            )
            == best
        )
    with pytest.raises(ValueError, match="short by 10 bytes"):
        solve_quant_plan(choices, 50, floor=4)
    assert solve_quant_plan(choices, 60, floor=4).format_for("0") == profile_format(4)
    with pytest.raises(ValueError, match="unsupported"):
        solve_quant_plan({"x": (QuantChoice(profile_format(3), 2, 0.0),)}, 100, floor=4)


def test_shadow_shape_and_accounting() -> None:
    with pytest.raises(ValueError, match="shadowed"):
        QuantPlan(
            rules=(ModuleQuantRule(".*", None), ModuleQuantRule("foo", profile_format(3)))
        ).validate({"foo": (8, 128)})
    with pytest.raises(ValueError, match="shape"):
        QuantPlan.uniform(profile_format(4)).validate({"foo": (8, 129)})
    b = quant_bytes(3, 128, profile_format(3), alignment=64, exceptions=1)
    assert (b.payload, b.scales, b.zeros, b.table, b.padding, b.total) == (144, 6, 0, 32, 9, 192)
    b2 = quant_bytes(3, 128, profile_format(2), alignment=64)
    assert (b2.payload, b2.scales, b2.zeros, b2.table) == (96, 6, 0, 2048)
    for bits in (2, 3):
        fmt = profile_format(bits)
        assert fmt is not None
        assert fmt.weight_name == "weight"
        assert fmt.zero_point_name == "weight_zero_point"
        assert fmt.symmetric is True
    assert sensitivity(torch.eye(3), torch.zeros(3, 3), torch.ones(2, 3)) == 3.0


@pytest.mark.parametrize("bits", [16, 8, 4, 3, 2])
def test_roundtrip(tmp_path: Path, bits: int) -> None:
    w = torch.randn(8, 128, generator=torch.Generator().manual_seed(4)).bfloat16()
    path = tmp_path / "archive.pt"
    report = quantize_checkpoint(
        {"proj.weight": w, "embed.weight": w.clone(), "bias": w[0]}, path, quant=f"A{bits}"
    )
    assert read_quant_plan(path) == report.plan
    loaded = reload_checkpoint(path)
    assert report.file_bytes == path.stat().st_size
    assert (
        report.resident_bytes
        == report.peak_load_bytes
        == sum(x.nbytes for group in loaded.values() for x in group)
    )
    dense = reload_checkpoint(path, dense=True)
    assert dense["proj.weight"][0].shape == w.shape
    assert (dense["proj.weight"][0].float() - w).square().mean() < (0.18 if bits == 2 else 0.12)
    assert report.bpw == 8 * report.resident_bytes / (2 * w.numel() + 128)


def test_tied_and_rare_experts(tmp_path: Path) -> None:
    w = torch.ones(4, 128)
    weights = {"embed.weight": w, "lm_head.weight": w, "experts.7.weight": w.clone()}
    budget = WeightBudget(2100, 20, 20, 12)
    path = tmp_path / "fit.pt"
    report = quantize_checkpoint(
        weights, path, budget=budget, quant="A4", calibration={"experts.7.weight": w[:2]}
    )
    assert report.routes == {"experts.7.weight": 2}
    assert report.resident_bytes == budget.available == 2048
    assert report.plan.format_for("experts.7.weight") is None
    result = reload_checkpoint(path)
    assert result["embed.weight"] is result["lm_head.weight"]
    with pytest.raises(ValueError, match="short by 1 bytes"):
        quantize_checkpoint(weights, path, budget=WeightBudget(2047), quant="A4")


def test_cli_convert(tmp_path: Path) -> None:
    header = json.dumps(
        {"p.weight": {"shape": [2, 128], "dtype": "BF16", "data_offsets": [0, 512]}}
    ).encode()
    model = tmp_path / "model.safetensors"
    model.write_bytes(len(header).to_bytes(8, "little") + header + bytes(512))
    path = tmp_path / "output.pt"
    args = ["quantize", str(model), "--output", str(path), "--quant", "A4"]
    assert main([*args, "--fit-vram", "1", "--kv-bytes", str((1 << 30) - 132)]) == 0
    assert reload_checkpoint(path)["p.weight"][0].shape == (2, 16)
    assert main(args) != 0


def test_bad_layout_same_bytes(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    quantize_checkpoint({"proj.weight": torch.ones(4, 128)}, path, quant="A4")
    data = torch.load(path, weights_only=True)
    data["tensors"]["0.0"] = data["tensors"]["0.0"].view(16, 4)
    torch.save(data, path)
    with pytest.raises(ValueError, match="layout"):
        reload_checkpoint(path, device="cuda")


def test_mixed_plan_identity_and_recipe(tmp_path: Path) -> None:
    w = torch.randn(16, 128)
    path = tmp_path / "plan.pt"
    report = quantize_checkpoint(
        {"proj.weight": w, "norm": w[0], "embed.weight": w.clone()}, path, quant="A2"
    )
    assert report.plan.default is None
    assert read_quant_plan(path) == report.plan
    data = torch.load(path, weights_only=True)
    assert data["recipes"]["proj.weight"]["bytes"] == 512 + 32 + 2048
    data["recipes"]["proj.weight"]["group"] = 64
    torch.save(data, path)
    with pytest.raises(ValueError, match="recipe"):
        reload_checkpoint(path)
    data["recipes"]["proj.weight"]["group"] = 128
    data["tensors"]["0.0"][0, 0] ^= 1
    torch.save(data, path)
    with pytest.raises(ValueError, match="identity"):
        reload_checkpoint(path)
