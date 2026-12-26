"""LUT2-4D, one byte per four weights. The checkpoint owns the BF16 codebook."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor, nn

from ayaka.core.errors import ModelLoadError
from ayaka.utils.dtypes import DType

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ayaka.ops.linear import LinearOps, W4Packing
    from ayaka.weights.quant import QuantFormat


__all__ = [
    "LUT2_VORONOI_4D_WORDS",
    "Lut2Method",
    "default_lut2_codebook",
    "dequantize_lut2",
    "lut2_linear",
    "quantize_lut2",
]

# Frozen nonseparable 256 x 4 BF16 4D Voronoi codebook fitted on 262,144 unit-Gaussian
# 4D vectors (farthest-point init + 80 Lloyd iterations, seed 17). Each uint64 packs four
# little-endian BF16 coordinates; achieves ~10.12 dB SQNR (-17.2% MSE vs 1D Cartesian 2-bit).
LUT2_VORONOI_4D_WORDS: Final[tuple[int, ...]] = (
    0x3C133DB1BCB4BCAA,
    0x3EC4BE913EA13F00,
    0xBF01BEF9BD403EDD,
    0x3E89BF3EBE573DD9,
    0xBEE8BF0D3EFEBD51,
    0x3DC83EACBE15BF4A,
    0x3E65BF053EF7BEF3,
    0xBF373D26BED1BEA9,
    0xBDE4BE90BF4D3E83,
    0xBE8F3F1EBEFF3EAC,
    0xBD553ECE3F3ABEB6,
    0x3E0E3E67BF55BE83,
    0xBE6DBF14BEC3BF14,
    0xBDD03F173EAF3F20,
    0x3F59BC14BEC43D05,
    0x3F133F1D3EBE3E4A,
    0xBF303E8E3E95BF07,
    0x3F013EC5BEAF3F22,
    0x3F2F3E7D3EA5BF16,
    0xBE013F7CBD16BE51,
    0xBE663A92BEBD3F70,
    0x3F26BED5BE8FBF22,
    0xBF573F1C3DD23E01,
    0xBF3F3DE03F293EB3,
    0x3D84BD8B3F8E3E0C,
    0xBF613DCEBF363EEB,
    0xBE80BDBF3EDCBF90,
    0x3F1A3F60BF13BE87,
    0xBE72BCBD3F343F83,
    0x3F94BD893F06BC1A,
    0x3EF9BEE5BEAA3F8D,
    0xBF72BF213E9CBF34,
    0xBE45BF903F153F10,
    0x3F8BBF60BE463E2F,
    0xBFB0BEA83D243E31,
    0xBE9B3E9CBF6ABF82,
    0xBEADBFACBEB53E74,
    0x3F3BBEA1BF8A3F10,
    0x3F343DC33F7D3F51,
    0x3F36BF983EFBBE28,
    0xBE033F8D3F7C3D55,
    0xBF633EB73D543F91,
    0xBF5A3F5FBF52BE84,
    0x3F1ABF0FBF94BEF5,
    0x3EF73FA6BE8F3F09,
    0x3F1FBF473F8D3E9B,
    0x3E69BF3ABD30BFA8,
    0xBEE6BEDD3F94BF49,
    0x3F1A3F993F0CBF06,
    0xBF16BE8BBFA3BF11,
    0xBE103F76BECF3F92,
    0xBE61BF73BF3F3F75,
    0xBF8DBF57BF2B3E68,
    0x3F413E98BF53BF86,
    0xBE11BFB93E9FBEFC,
    0x3EB53F2ABFA63EF5,
    0xBE98BF1F3DFF3FB6,
    0x3F46BE8B3FA1BF09,
    0xBFA4BD383F59BED8,
    0xBF34BE88BE9DBFB0,
    0x3FAB3F65BCADBD81,
    0x3E9DBFABBF13BF23,
    0xBF4F3F6CBE4CBF84,
    0xBE90BF86BF9ABDE2,
    0xBE213F8F3F17BF81,
    0x3EF3BFA43CF13F60,
    0x3F533F363F9C3D0A,
    0x3EA23ECC3F72BF9E,
    0x3F983F123E813F74,
    0x3F8EBF213ED6BF74,
    0x3EC93F823F3C3F81,
    0x3FA5BEEF3EF73F4A,
    0xBF75BF3E3F243F6E,
    0x3EB23E993E2D3FCB,
    0xBF46BF013FAF3E0D,
    0x3FC33D78BE9FBF19,
    0x3FA33F10BF453EFF,
    0xBF593F213FA2BE96,
    0xBFC73EC0BE0ABEFC,
    0x3E1E3F9BBEFFBF85,
    0x3F4E3DE63DD3BFBC,
    0xBE133FB6BF663E33,
    0x3FABBE84BEDF3F6C,
    0xBDD7BF9C3F96BE63,
    0xBF6A3FAA3ED5BEC0,
    0xBFA8BF17BF17BF37,
    0xBF1A3F18BFBC3E9B,
    0x3DB4BDA5BFDCBDED,
    0xBF93BF01BEC03F90,
    0xBE07BDE4BFB43F7E,
    0xBF6E3F723F493F4D,
    0x3F11BF9ABF863ED0,
    0xBB943EDCBE4ABFD6,
    0xBEC33FCE3E923F00,
    0xBF96BFA23E8F3DD8,
    0xBF60BFB1BECDBF17,
    0x3EE5BF483F383FAE,
    0xBF803EBD3F3CBF9F,
    0x3F123EABBF673FB4,
    0x3EB4BEF0BF7EBFB1,
    0x3E61BF183F6CBFB5,
    0x3D363EA53FDABF04,
    0x3D553F64BFB7BF28,
    0xBF913F9ABE9D3F2B,
    0xBDCC3F243FC43F37,
    0xBF373F15BF853F9B,
    0x3F863EB4BFBABE8E,
    0xBDE8BF1A3FC23F5D,
    0x3F903F85BDFEBF87,
    0xBFD73F253F023E51,
    0xBF54BF1FBFBE3F11,
    0x3E023FEEBE0CBEBD,
    0xBFC0BCE1BF98BDEA,
    0x3F653FD13ED43E8C,
    0xBFDF3E94BF033F15,
    0x3FB23F1F3F53BF5C,
    0xBF05BF973E9ABFB4,
    0x3F12BFEDBE263E64,
    0x3FC6BF1DBF85BD86,
    0xBF7F3DB13FB03F86,
    0x3FFF3DCEBDC43E94,
    0xBFDDBEE53F683E95,
    0xBFA93F02BF58BF97,
    0x3FB3BF9ABF01BF4B,
    0x3FE2BF6A3F17BE35,
    0xBE843FB53E953FBF,
    0xBF18BF90BF8ABFA5,
    0xBEDFBD2BBF174001,
    0x3E993DAC3FAE3FDB,
    0xBF59BFCFBDB23F9E,
    0xBF2E3EDF3F3A3FF8,
    0x3F1FBE1140073EDC,
    0x3F683FACBF023FBB,
    0x3F9B3FBDBF963DEE,
    0x3FE73F543F7F3EAE,
    0x3F33BFA23FAEBF8A,
    0xBF3D3FF6BF64BF06,
    0xBF8FBFBF3FAEBE47,
    0xBFF3BE1F3DB9BFA8,
    0x3F20BFE23DB9BFB1,
    0x3F8EBF99BF0E3FCB,
    0xBFE23FBABEA2BED2,
    0x3FA5BED63F143FEA,
    0x3FD7BE933FC73EE4,
    0x3FB53F93BF96BF75,
    0xBF023F833EF1C002,
    0xBF583ECAC006BF1B,
    0x3F4ABDE8C00B3F11,
    0x3EE33F9C3FD8BF8B,
    0xBFF53E0E3F033FAA,
    0xBFE3BF7E3F69BF61,
    0x3EDF3FE83FB73EF4,
    0x3E593FA8BFC43FA4,
    0x3F1DBFFA3F923F13,
    0xBEE5BC4DBFB5BFF4,
    0x3FA3BF2BBEC4BFF6,
    0x3CA3BD203F15C018,
    0x3DDDBF5C4010BECD,
    0x3FD0BFB93F273F6E,
    0xBF0DC00F3F343F06,
    0xBF95BEC53FFCBF55,
    0x3E9EBF4BBFCB3FD7,
    0xBE1CBF4FC007BF85,
    0xBE4DC01EBE6CBE27,
    0xBF1B3F163FE2BFC7,
    0xBF363DE340193DDB,
    0xBFADBFF7BF513E88,
    0x40113D3C3F67BF15,
    0xBF563FD73F95BF98,
    0xBF54BF433F9E3FF0,
    0x3FCFBE7EBFBDBF9C,
    0xBFCC3FB2BFA93EB9,
    0xBF3D3FF2BF583F9F,
    0xBD6440173F59BEAF,
    0xBDE4C005BF843F82,
    0x3FAE3F203FC33FB0,
    0xBFC73FDB3F863E45,
    0xBDC5BFE13F673FCC,
    0xC012BF84BEB0BEA0,
    0x3F263FED3DF1BFCF,
    0x3F4FBE37BF2D4014,
    0x3FFB3FB6BE903F42,
    0xBE5FBFFCBFC9BEDC,
    0x3FB33F20BFD33F9D,
    0xBF91BF85BFA93FCA,
    0x3FB0BC9F3FA5BFDF,
    0xBE90BF5CBF05C016,
    0xBF23BFBD3FBBBFB0,
    0xBD9DBFA4BEA6400D,
    0x3FACC0093E8EBED8,
    0x3FA43F453E854005,
    0x3EC8400DBF9D3EB5,
    0x4008BFA8BEDF3F03,
    0x3FBEBF80BFCC3F78,
    0x3D87BFA2C00C3F18,
    0x3FF93EC7BE73BFD5,
    0x3FA2BFB23FE5BE33,
    0xBFCABED4BFC5BFA9,
    0xBFDB3E87BFDB3F6C,
    0x3F773F7E3F41C005,
    0xC024BD603ED6BE0E,
    0xBFEE3F193FD03F13,
    0x3E49BE894001BFD0,
    0x3F043EC9C009BFAD,
    0xC011BF3ABF183F68,
    0xBEFE3F9BBF70C004,
    0x3F3F3F0DBF69C012,
    0x3FAE3E3E4008BF2B,
    0xBF9D3E44BE81C013,
    0x40013DD5BF153FC9,
    0xBFA3C00A3EE3BF28,
    0x3E8A401ABCDD3F82,
    0xBFC63F0CBF423FF6,
    0x3F88BF7DC00ABEF5,
    0xBF113FBA4008BE39,
    0xBF0B3FC4C0053E48,
    0xBFB1BF383CF1400A,
    0x3F89C009BF93BE0E,
    0xBFF53F1C3FC2BF59,
    0x3E13C0163F83BF37,
    0xBF9BBF0C3F80C005,
    0xBF943FA5BFDCBF89,
    0xBF37BE3AC0233EA2,
    0x40103EABBFB33DAD,
    0x3F243F6FC01BBCBE,
    0x3F74BF7A3FEA3FB3,
    0xBFC9BF98BFE7BE5F,
    0xBFD6BFB0BE8CBFC7,
    0xBF443FD93FCA3F8E,
    0x3F353F8340183E33,
    0x3FECBF943F5CBFA9,
    0xBD8E3F89BF09401A,
    0xBF494009BDFCBFB5,
    0xBFF43F8C3EA1BFC2,
    0x40183F8FBDFCBF1C,
    0x3FB73FEA3F9BBF22,
    0xBFEFBFCB3F1E3F6E,
    0x3F40BFCEBFA2BFCB,
    0x3E8F3FA63F8F4004,
    0x3FA83FF13F4A3F9B,
    0xBF0DBFBB40073F38,
    0xBF92401D3C993E67,
    0x3F9E4018BE78BEDF,
    0x4022BF12BED8BF39,
    0xC0173F96BCF23F40,
    0x3EB63FFBBFB4BFA1,
    0x3F0CBF983F35C016,
    0x3DF0BE823F23402C,
    0xBEEF3ECEC0083FDA,
    0xBFB23FC33EFA3FEA,
    0xBF0AC013BF06BFB7,
    0x4026BD913F1C3F77,
    0x3F5EC013BD863FB5,
    0xC0213F06BF8BBF0A,
    0xBEA23EA4401D3FB9,
    0xBFFEBF4A3FEA3F51,
)


def default_lut2_codebook(device: torch.device | str | None = None) -> Tensor:
    """Return the frozen contiguous ``[256, 4]`` BF16 4D Voronoi codebook on ``device``."""
    raw = bytearray(struct.pack("<256Q", *LUT2_VORONOI_4D_WORDS))
    table = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(256, 4)
    return table.to(device=device).contiguous() if device is not None else table.contiguous()


def quantize_lut2(
    weight: Tensor, *, group_size: int = 128, table: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    if (
        weight.ndim != 2
        or group_size < 32
        or group_size % 32
        or weight.shape[1] % group_size
        or not weight.numel()
        or not weight.is_floating_point()
        or not torch.isfinite(weight).all().item()
    ):
        raise ValueError("expected a finite [N,K] matrix with whole groups of 32")
    # Default to the frozen nonseparable 4D Voronoi table; callers may pass any [256, 4] BF16 table.
    if table is None:
        table = default_lut2_codebook(device=weight.device)
    if (
        table.shape != (256, 4)
        or table.dtype != torch.bfloat16
        or not table.is_contiguous()
        or table.device != weight.device
        or not torch.isfinite(table).all().item()
    ):
        raise ValueError("expected a finite contiguous [256,4] BF16 codebook")
    w = weight.float().reshape(weight.size(0), -1, group_size)
    scale = w.square().mean(-1).sqrt().to(weight.dtype)
    if not torch.isfinite(scale).all().item():
        raise ValueError("unrepresentable LUT2 scale")
    normalized = w / torch.where(scale == 0, 1.0, scale).float()[..., None]
    centers = table.float()
    bias = centers.square().sum(-1)
    vectors = normalized.reshape(-1, 4)
    ids = [
        torch.addmm(bias, vectors[i : i + 4096], centers.T, alpha=-2).argmin(-1).byte()
        for i in range(0, vectors.size(0), 4096)
    ]
    return torch.cat(ids).reshape(weight.size(0), -1), scale, table


def _check(codes: Tensor, scales: Tensor, table: Tensor) -> int:
    if (
        codes.dtype != torch.uint8
        or codes.ndim != 2
        or not codes.numel()
        or table.dtype != torch.bfloat16
        or table.shape != (256, 4)
    ):
        raise ValueError("invalid byte codes or 4D codebook")
    if (
        scales.ndim != 2
        or scales.size(0) != codes.size(0)
        or not scales.size(1)
        or not scales.is_floating_point()
        or (4 * codes.size(1)) % (32 * scales.size(1))
    ):
        raise ValueError("invalid LUT2 scale groups")
    if any(t.device != codes.device or not t.is_contiguous() for t in (codes, scales, table)):
        raise ValueError("expected contiguous weights on a single device")
    return 4 * codes.size(1) // scales.size(1)


def dequantize_lut2(codes: Tensor, scales: Tensor, table: Tensor) -> Tensor:
    width = _check(codes, scales, table)
    w = table[codes.long()].float().reshape(*scales.shape, width)
    return (w * scales.float()[..., None]).flatten(1).to(scales.dtype)


def lut2_linear(
    x: Tensor, codes: Tensor, scales: Tensor, table: Tensor, *, native: bool = False
) -> Tensor:
    """Use the optional SM80 kernel only on explicit request. No activation rotation."""
    width = _check(codes, scales, table)
    if (
        x.ndim != 2
        or x.size(1) != codes.size(1) * 4
        or x.device != codes.device
        or x.dtype != scales.dtype
    ):
        raise ValueError("activation and LUT2 shapes or dtypes do not match")
    if native and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        from ayaka.ops.backends.cuda.kernels import lut2_gemm

        out = x.new_empty((x.size(0), codes.size(0)))
        if lut2_gemm(x.contiguous(), codes, scales, table, out, width):
            return out
    return torch.nn.functional.linear(x, dequantize_lut2(codes, scales, table))


class Lut2Method:
    """QuantMethod using a shared per-projection 256 x 4 BF16 codebook."""

    def __init__(self, recipe: QuantFormat, *, native: bool = False) -> None:
        if recipe.producer != "lut2" or not recipe.group_size:
            raise ValueError("expected a LUT2 group recipe")
        self._format = recipe
        self.group_size = recipe.group_size
        self.native = native

    @property
    def format(self) -> QuantFormat:
        return self._format

    def create(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> tuple[nn.Parameter, nn.Parameter]:
        if in_features % self.group_size:
            raise ModelLoadError("LUT2 requires complete groups")
        return (
            nn.Parameter(
                torch.empty((out_features, in_features // 4), device=device, dtype=torch.uint8),
                requires_grad=False,
            ),
            nn.Parameter(
                torch.empty(
                    (out_features, in_features // self.group_size), device=device, dtype=dtype
                ),
                requires_grad=False,
            ),
        )

    def create_extra(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> Mapping[str, nn.Parameter]:
        del in_features, out_features, dtype
        return {
            "weight_zero_point": nn.Parameter(
                default_lut2_codebook(device=device), requires_grad=False
            )
        }

    def stored_shape(self, parameter: str, rows: int, in_features: int) -> tuple[int, ...]:
        if parameter == "weight":
            return rows, in_features // 4
        if parameter == "weight_scale":
            return rows, in_features // self.group_size
        if parameter == "weight_zero_point":
            return 256, 4
        return (rows,)

    def part_dim(self, parameter: str) -> int:
        del parameter
        return 0

    def part_rows(self, parameter: str, rows: Sequence[int]) -> tuple[int, ...]:
        if parameter == "weight_zero_point":
            raise ModelLoadError("cannot split a LUT2 codebook by row")
        return tuple(rows)

    def stored_dtype(self, parameter: str, compute: DType) -> DType:
        if parameter == "weight":
            return DType.UINT8
        if parameter == "weight_zero_point":
            return DType.BF16
        return compute

    def fill(self, parameter: str, target: Tensor, tensor: Tensor) -> None:
        del parameter
        target.copy_(tensor)

    def apply(
        self,
        ops: LinearOps,
        x: Tensor,
        weight: Tensor,
        scale: Tensor | None,
        bias: Tensor | None,
        out: Tensor,
        *,
        zero_point: Tensor | None = None,
        input_scale: Tensor | None = None,
        packing: W4Packing | None = None,
    ) -> None:
        del ops, input_scale, packing
        if scale is None or zero_point is None:
            raise ModelLoadError("missing LUT2 scale or table")
        result = lut2_linear(
            x.reshape(-1, x.size(-1)), weight, scale, zero_point, native=self.native
        )
        if bias is not None:
            result.add_(bias)
        out.copy_(result.reshape_as(out))
