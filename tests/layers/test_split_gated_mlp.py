"""Verify both parts of a gated feed-forward layer against its original output."""

import pytest

torch = pytest.importorskip("torch")

from ayaka.layers.ffn.dense import GatedActivation, GatedMLP  # noqa: E402
from ayaka.ops.backend import load_backend  # noqa: E402
from ayaka.utils.dtypes import DType  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_tanh"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("split", [0, 1, 6, 12, 13])
def test_split_matches_full_projection(activation: GatedActivation, bias: bool, split: int) -> None:
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    layer = GatedMLP(
        8, 13, activation=activation, bias=bias, ops=ops, dtype=torch.float32, device="cpu"
    )
    generator = torch.Generator().manual_seed(13)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.normal_(0, 0.2, generator=generator)
        rows = torch.randn(2, 3, 8, generator=generator)
        torch.testing.assert_close(
            layer.forward_split(rows, split), layer(rows), rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize("split", [-1, 14])
def test_invalid_channel_count_is_rejected(split: int) -> None:
    ops = load_backend(("torch",), device="cpu", dtype=DType.FP32)
    layer = GatedMLP(8, 13, ops=ops, dtype=torch.float32, device="cpu")
    with pytest.raises(ValueError, match="first_channels"):
        layer.forward_split(torch.ones(1, 8), split)


@pytest.mark.parametrize("precision", [DType.BF16, DType.FP16])
@pytest.mark.parametrize("split", [0, 5, 13])
def test_strided_inputs_and_empty_batch(precision: DType, split: int) -> None:
    ops = load_backend(("torch",), device="cpu", dtype=precision)
    dtype = torch.bfloat16 if precision is DType.BF16 else torch.float16
    layer = GatedMLP(8, 13, bias=True, ops=ops, dtype=dtype, device="cpu")
    generator = torch.Generator().manual_seed(137)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 0.2, generator=generator)
        rows = torch.randn(2, 3, 16, generator=generator, dtype=dtype)[..., ::2]
        assert not rows.is_contiguous()
        for values in (rows, rows[:0]):
            torch.testing.assert_close(
                layer.forward_split(values, split), layer(values), rtol=0.02, atol=0.004
            )
