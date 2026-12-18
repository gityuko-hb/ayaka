"""Compare the tensor layout with a scalar little-endian bit stream."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from ayaka.layers.quantization.lut3 import (  # noqa: E402
    dequantize_lut3_weights,
    pack_lut3_weights,
    quantize_lut3_weights,
    unpack_lut3_weights,
)

pytestmark = pytest.mark.unit


def test_packing_matches_scalar_bits_across_word_boundaries() -> None:
    codes = [(index * 5 + 3) % 8 for index in range(64)]
    indices = torch.tensor([codes])
    packed = pack_lut3_weights(indices)
    stream = sum(value << (3 * index) for index, value in enumerate(codes))
    assert packed.shape == (1, 6)
    assert [word & 0xFFFFFFFF for word in packed[0].tolist()] == [
        stream >> (32 * index) & 0xFFFFFFFF for index in range(6)
    ]
    assert torch.equal(unpack_lut3_weights(packed), indices)


@pytest.mark.parametrize("invalid", [-1, 8])
def test_packing_rejects_out_of_range_indices(invalid: int) -> None:
    with pytest.raises(ValueError, match="range"):
        pack_lut3_weights(torch.full((1, 32), invalid))


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_reference_projection_matches_nearest_centroids(group_size: int) -> None:
    weight = torch.randn(5, 128, generator=torch.Generator().manual_seed(20))
    weight[0].zero_()
    packed, scales, codebook = quantize_lut3_weights(weight, group_size=group_size)
    dense = dequantize_lut3_weights(packed, scales, codebook)
    assert torch.count_nonzero(dense[0]).item() == 0
    expanded = scales.repeat_interleave(group_size, dim=1)
    levels = expanded.unsqueeze(-1) * codebook
    closest = (weight.unsqueeze(-1) - levels).abs().argmin(-1)
    expected = levels.gather(-1, closest.unsqueeze(-1)).squeeze(-1)
    rows = torch.randn(3, 128, generator=torch.Generator().manual_seed(11))
    torch.testing.assert_close(dense, expected)
    torch.testing.assert_close(rows @ dense.T, rows @ expected.T)


def test_bad_group_size_and_truncated_payload_fail_early() -> None:
    with pytest.raises(ValueError, match="group_size"):
        quantize_lut3_weights(torch.ones(1, 32), group_size=0)
    with pytest.raises(ValueError, match="qweight"):
        unpack_lut3_weights(torch.zeros(1, 2, dtype=torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_extremes_and_zero_group(dtype: Any) -> None:
    weights = torch.tensor([1e19, 1e-25, 0.0, -1e19], dtype=dtype)[:, None].expand(4, 128)
    packed, scales, book = quantize_lut3_weights(weights)
    torch.testing.assert_close(scales[:, 0], weights[:, 0].abs(), rtol=0, atol=0)
    dense = dequantize_lut3_weights(packed, scales, book)
    assert torch.isfinite(dense).all()
    assert torch.equal(dense.sign(), weights.sign())


def test_zero_width_rejected_and_centroid_chunks_match() -> None:
    with pytest.raises(ValueError, match="in_features"):
        quantize_lut3_weights(torch.empty(1, 0))
    packed, scales, book = quantize_lut3_weights(torch.ones(513, 128))
    torch.testing.assert_close(packed[0], packed[-1])
    book[0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        dequantize_lut3_weights(packed, scales, book)
