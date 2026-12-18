"""Checks on the SealKV reference format, independent of the device allocator."""

from __future__ import annotations

import pytest

from ayaka.kvcache.sealkv import (
    SEALKV_BLOCK_SIZE,
    SEALKV_K2V2_CODEC,
    SEALKV_K4V2_CODEC,
    SEALKV_K4V4_CODEC,
    SealKVSpec,
    sealkv_record_bytes,
    sealkv_seal_reference,
    sealkv_unseal_reference,
)
from ayaka.utils.dtypes import DType

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("head_dim", [64, 128, 192, 256])
@pytest.mark.parametrize("bits", [2, 4])
def test_sealkv_record_alignment_and_compression(head_dim: int, bits: int) -> None:
    rec = sealkv_record_bytes(head_dim, bits)
    assert rec % 16 == 0
    raw_head_block = SEALKV_BLOCK_SIZE * head_dim * 2  # BF16
    assert rec < raw_head_block


def test_sealkv_spec_compression_ratios_and_effective_bits() -> None:
    k4v4 = SealKVSpec(
        num_layers=32, num_kv_heads=8, head_dim=128, dtype=DType.BF16, codec=SEALKV_K4V4_CODEC
    )
    k4v2 = SealKVSpec(
        num_layers=32, num_kv_heads=8, head_dim=128, dtype=DType.BF16, codec=SEALKV_K4V2_CODEC
    )
    k2v2 = SealKVSpec(
        num_layers=32, num_kv_heads=8, head_dim=128, dtype=DType.BF16, codec=SEALKV_K2V2_CODEC
    )
    assert 3.55 < k4v4.compression_ratio_sealed() < 3.65
    assert 4.60 < k4v2.compression_ratio_sealed() < 4.70
    assert 6.50 < k2v2.compression_ratio_sealed() < 6.65
    # Whole-cache bits shrink toward sealed payload bits at 64K
    assert k4v2.effective_bits_per_value(65536) < 3.60
    assert k2v2.effective_bits_per_value(65536) < 2.60
    assert k4v2.effective_bits_per_value(4096) > k4v2.effective_bits_per_value(65536)


@pytest.mark.parametrize(("bits", "code"), [(2, 0xAA), (4, 0x88)])
def test_zero_vector_has_fixed_codes_scales_and_padding(bits: int, code: int) -> None:
    signs = torch.ones(64)
    blocks = torch.zeros((1, 16, 1, 64))
    packed = sealkv_seal_reference(blocks, signs, bits=bits)
    expected = bytes([code]) * (128 * bits) + bytes(32) + bytes([0x88]) * 32 + bytes(16)
    assert bytes(packed.flatten().tolist()) == expected
    restored = sealkv_unseal_reference(packed, signs, head_dim=64, bits=bits, dtype=torch.float32)
    assert torch.equal(restored, blocks)


@pytest.mark.parametrize("width", [64, 128, 192, 256])
@pytest.mark.parametrize(("bits", "limit"), [(2, 0.42), (4, 0.16)])
def test_round_trip_preserves_head_order_and_bounds_error(
    width: int, bits: int, limit: float
) -> None:
    generator = torch.Generator().manual_seed(41)
    signs = torch.randint(0, 2, (width,), generator=generator).float() * 2 - 1
    blocks = torch.randn((2, 3, 16, width), generator=generator).bfloat16().transpose(1, 2)
    packed = sealkv_seal_reference(blocks, signs, bits=bits)
    assert packed.shape == (2, 3, sealkv_record_bytes(width, bits))
    assert torch.equal(packed, sealkv_seal_reference(blocks.contiguous(), signs, bits=bits))
    restored = sealkv_unseal_reference(packed, signs, head_dim=width, bits=bits, dtype=blocks.dtype)
    assert restored.dtype == blocks.dtype
    assert (restored.float() - blocks.float()).square().mean().sqrt().item() < limit


def test_reject_invalid_layout_before_reading_codes() -> None:
    with pytest.raises(ValueError, match="block_size"):
        sealkv_seal_reference(torch.zeros(1, 15, 1, 64), torch.ones(64), bits=2)
    with pytest.raises(ValueError, match="signs"):
        sealkv_seal_reference(torch.zeros(1, 16, 1, 64), torch.ones(1), bits=2)
    with pytest.raises(ValueError, match="uint8"):
        sealkv_unseal_reference(
            torch.zeros(1, 1, 5, dtype=torch.uint8),
            torch.ones(64),
            head_dim=64,
            bits=4,
            dtype=torch.float32,
        )


@pytest.mark.parametrize("bad", ["zero", "nan", "half", "device"])
def test_bad_signs_rejected_in_both_directions(bad: str) -> None:
    raw = torch.ones(1, 16, 1, 192)
    signs = torch.ones(192)
    packed = sealkv_seal_reference(raw, signs, bits=4)
    if bad == "half":
        signs = signs.half()
    elif bad == "device":
        signs = signs.to("meta")
    else:
        signs[-1] = 0 if bad == "zero" else float("nan")
    with pytest.raises(ValueError, match="signs"):
        sealkv_seal_reference(raw, signs, bits=4)
    with pytest.raises(ValueError, match="signs"):
        sealkv_unseal_reference(packed, signs, head_dim=192, bits=4, dtype=raw.dtype)
