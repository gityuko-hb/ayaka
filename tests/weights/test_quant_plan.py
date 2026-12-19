"""Match canonical module names before handing any tensors to a loader."""

import pytest

from ayaka.utils.dtypes import DType
from ayaka.weights.quant import QuantFormat
from ayaka.weights.quant_plan import ModuleQuantRule, QuantPlan

pytestmark = pytest.mark.unit


def test_first_match_wins_and_none_preserves_compute_precision() -> None:
    default = QuantFormat("fp8", DType.FP8_E4M3, "tensor", None, "scale")
    grouped = QuantFormat("awq", DType.INT4, "group", None, "scales", group_size=128)
    plan = QuantPlan(
        default,
        (
            ModuleQuantRule(r"layers\.0\.mlp", None),
            ModuleQuantRule(r"layers\.\d+\.mlp", grouped),
        ),
    )
    assert plan.format_for("layers.0.mlp") is None
    assert plan.format_for("layers.2.mlp") is grouped
    assert plan.format_for("layers.2.mlp.extra") is default
    assert plan.format_for("other.layers.2.mlp") is default
    assert plan.producers == frozenset({"fp8", "awq"})
    assert QuantPlan.uniform(default).format_for("layers.0.mlp") is default
    assert not QuantPlan.uniform(None).producers


def test_reject_invalid_rules_before_loading_weights() -> None:
    with pytest.raises(ValueError, match="invalid module"):
        ModuleQuantRule("[", None)
    with pytest.raises(ValueError, match="empty module"):
        ModuleQuantRule("", None)
    rule = ModuleQuantRule("linear", None)
    with pytest.raises(ValueError, match="duplicate"):
        QuantPlan(None, (rule, rule))


def test_shadowed_rule_and_missing_projection_are_distinguishable_from_default() -> None:
    fp8 = QuantFormat("fp8", DType.FP8_E4M3, "tensor", None, "scale")
    plan = QuantPlan(
        fp8,
        (
            ModuleQuantRule(r"layers\.\d+\.in_proj_[ab]", None),
            ModuleQuantRule(r"layers\.0\.in_proj_a", fp8),
            ModuleQuantRule(r"layers\.\d+\.qkv_proj", fp8),
            ModuleQuantRule(r"layers\.\d+\.q_proj", None),
        ),
    )
    names = ("layers.0.in_proj_a", "layers.1.in_proj_b", "layers.1.qkv_proj")
    assert plan.unused_patterns(names) == (plan.rules[1].pattern, plan.rules[3].pattern)
    assert [plan.format_for(n) for n in names] == [None, None, fp8]
