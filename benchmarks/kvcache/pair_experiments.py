"""Opt-in, isolated SealKV ablations. Never publishes records to a production cache."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

import torch
from torch import Tensor

from ayaka.kvcache._hadamard import walsh_hadamard_transform
from ayaka.kvcache._pairs import pair_table
from ayaka.kvcache.prefix.hashing import ChainRoot
from ayaka.kvcache.sealkv import _pairwise_mean_16_torch, _seal_rms

# Same Gaussian fixture and Lloyd initialization as the v2 pair tables.
_TABLES = {
    6: (
        1070809093,
        947798305,
        1006515233,
        981744913,
        854341959,
        961427931,
        1076180414,
        1097284292,
        837628620,
        1013792566,
        873282727,
        890519310,
        1039480060,
        1052851322,
        1018116726,
        949040021,
    ),
    7: (
        1052917150,
        899498275,
        951726319,
        934820968,
        807679865,
        965818252,
        1087714525,
        1082145821,
        788476151,
        973619137,
        831404637,
        874987016,
        989868446,
        1054489208,
        943143445,
        896348387,
        911292261,
        1018573397,
        1085751228,
        817839250,
        1022639137,
        1013596612,
        1034436660,
        986135422,
        1042559704,
        1016544787,
        862011329,
        1005795493,
        1029650621,
        1108949441,
        971259278,
        1068643558,
    ),
    5: (
        1058455197,
        -1139458062,
        891793213,
        -1166951252,
        -1286332394,
        841234582,
        1045050048,
        1079852097,
        -1329415792,
        -1087849017,
        -1235404469,
        -1139196926,
        -1114327023,
        984268090,
        -1104202438,
        -1181305095,
        -1157877108,
        -1061506511,
        949010543,
        -1270596242,
        1019886519,
        -1182941106,
        -1073660717,
        934787586,
        977483411,
        1021329330,
        807157871,
        932658420,
        999994372,
        1084995070,
        449297838,
        1034992082,
    ),
}


@dataclass(frozen=True)
class LayerGroups:
    """A static assignment, immutable across graph replays and prefix reuse."""

    pairs: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.pairs or not set(self.pairs) <= {(8, 4), (6, 6), (7, 5)}:
            raise ValueError("unsupported pair allocation")

    def groups(self) -> dict[tuple[int, int], tuple[int, ...]]:
        return {
            p: tuple(i for i, q in enumerate(self.pairs) if p == q) for p in sorted(set(self.pairs))
        }

    def identity(
        self, seed: int, layout: str, angles: tuple[float, ...], role_scale: bool, folded: bool
    ) -> str:
        fields = (
            self.pairs,
            _TABLES,
            pair_table(2),
            pair_table(4),
            seed,
            layout,
            angles,
            role_scale,
            folded,
        )
        return (
            "sealkv_experiment_v2_"
            + hashlib.blake2b(repr(fields).encode(), digest_size=16).hexdigest()
        )

    @staticmethod
    def stride(p: int, dim: int = 128, heads: int = 8) -> int:
        return math.ceil((dim * p + 34 + dim // 2) / 16) * 16 * heads


def pack(codes: Tensor, p: int) -> Tensor:
    """Eight pairs give p bytes, including fields spanning byte boundaries."""
    group = codes.reshape(*codes.shape[:-1], -1, 8).long()
    shift = torch.arange(8, device=codes.device) * p
    word = (group << shift).sum(-1, keepdim=True)
    return (word >> (8 * torch.arange(p, device=codes.device))).byte().flatten(-2)


def unpack(packed: Tensor, p: int) -> Tensor:
    group = packed.reshape(*packed.shape[:-1], -1, p).long()
    word = (group << (8 * torch.arange(p, device=packed.device))).sum(-1, keepdim=True)
    return (
        ((word >> (p * torch.arange(8, device=packed.device))) & ((1 << p) - 1)).byte().flatten(-2)
    )


def rotate(x: Tensor, signs: Tensor, angles: Tensor | None, *, inverse: bool = False) -> Tensor:
    """Column convention T = R H S. Apply the stride-1 butterfly last for R H2."""
    if angles is None:
        return (
            walsh_hadamard_transform(x) * signs if inverse else walsh_hadamard_transform(x * signs)
        )
    c, s = angles.cos(), angles.sin()

    # H2 is symmetric. The inverse of R H2 is H2 R^T.
    def outer(y: Tensor) -> Tensor:
        return walsh_hadamard_transform(y.transpose(-1, -2)).transpose(-1, -2)

    if inverse:
        u, v = x[..., ::2], x[..., 1::2]
        a, b = ((c - s) * u + (c + s) * v), ((c + s) * u + (s - c) * v)
        return outer(torch.stack((a, b), dim=-1)).flatten(-2) * signs / math.sqrt(2)
    y = outer((x * signs).reshape(*x.shape[:-1], -1, 2))
    a, b = y[..., 0], y[..., 1]
    return torch.stack(((c - s) * a + (c + s) * b, (s + c) * a + (s - c) * b), dim=-1).flatten(
        -2
    ) / math.sqrt(2)


def fold_vo(
    wv: Tensor,
    bv: Tensor | None,
    wo: Tensor,
    signs: Tensor,
    angles: Tensor,
    *,
    linear_gqa: bool,
    mla_gain: bool = False,
    lora: bool = False,
    gated: bool = False,
) -> tuple[Tensor, Tensor | None, Tensor]:
    """Offline V/O transform for ordinary linear grouped-query attention only."""
    d = signs.numel()
    if (
        not linear_gqa
        or mla_gain
        or lora
        or gated
        or wv.ndim != 2
        or wo.ndim != 2
        or wv.size(0) % d
        or wo.size(1) % wv.size(0)
        or (bv is not None and bv.shape != (wv.size(0),))
    ):
        raise ValueError("folding requires linear GQA without MLA gain, adapters or gates")

    def fold(y: Tensor) -> Tensor:
        return rotate(y.float().reshape(-1, d), signs, angles).reshape_as(y).to(y.dtype)

    return fold(wv.T).T.contiguous(), None if bv is None else fold(bv), fold(wo)


def role_scale(r: Tensor, z: Tensor, *, key: bool) -> Tensor:
    denom = z.square().sum(-1, keepdim=True)
    safe = torch.where(denom > 0, denom, 1.0)
    value = (
        (r.square().sum(-1, keepdim=True) / safe).sqrt()
        if key
        else (r * z).sum(-1, keepdim=True) / safe
    )
    return torch.where(denom > 0, value, 0.0).clamp(0.0, 65504.0).half().float()


def total_norm_scale(y: Tensor, mu: Tensor, r: Tensor, z: Tensor) -> Tensor:
    """Solve ||mu + a * z||_2 = ||y||_2 for a > 0, falling back to residual norm ratio."""
    zz = z.square().sum(-1, keepdim=True)
    mz = (mu * z).sum(-1, keepdim=True)
    diff = y.square().sum(-1, keepdim=True) - mu.square().sum(-1, keepdim=True)
    disc = mz.square() + zz * diff
    safe_zz = torch.where(zz > 0, zz, 1.0)
    quad = (-mz + disc.clamp_min(0.0).sqrt()) / safe_zz
    fallback = role_scale(r, z, key=True)
    valid = (zz > 0) & (disc >= 0) & (quad > 0)
    return torch.where(valid, quad, fallback).clamp(0.0, 65504.0).half().float()


def _table(p: int, device: torch.device) -> Tensor:
    table = (
        pair_table(p // 2)
        if p in (8, 4)
        else [struct.unpack("<ee", struct.pack("<i", w)) for w in _TABLES[p]]
    )
    return torch.tensor(table, dtype=torch.float32, device=device)


def encode(
    x: Tensor, p: int, *, approx: bool = False, book: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    if book is None:
        book = _table(p, x.device)
    a, b = x[..., ::2], x[..., 1::2]
    flags = torch.zeros_like(a, dtype=torch.uint8)
    if p >= 6:
        sign = 5 if p == 8 else p - 2
        flags = ((a < 0).byte() << sign) | ((b < 0).byte() << (sign + 1))
        a, b = a.abs(), b.abs()
        if p == 8:
            flags |= (b > a).byte() << 7
            a, b = torch.maximum(a, b), torch.minimum(a, b)
    if approx:
        axis = torch.arange(8, device=x.device) + 0.5
        axis = axis / 2 if p == 8 else axis - 4
        cells = torch.cartesian_prod(axis, axis)
        ids = (cells[:, None] - book).square().sum(-1).topk(4, largest=False).indices.sort().values

        def address(y: Tensor) -> Tensor:
            return (2 * y if p == 8 else y + 4).floor().long().clamp(0, 7)

        candidates = ids[address(a) * 8 + address(b)]
        z = book[candidates]
        dist = (a[..., None] - z[..., 0]).square() + (b[..., None] - z[..., 1]).square()
        idx = candidates.gather(-1, dist.argmin(-1, keepdim=True)).squeeze(-1)
    else:
        idx = ((a[..., None] - book[:, 0]).square() + (b[..., None] - book[:, 1]).square()).argmin(
            -1
        )
    payload = pack(idx.byte() | flags, p)
    codes = unpack(payload, p)
    return _decode(codes, p, book), codes


def _decode(codes: Tensor, p: int, book: Tensor) -> Tensor:
    z = book[(codes & (len(book) - 1)).long()]
    if p == 8:
        z = torch.where((codes >= 128).unsqueeze(-1), z.flip(-1), z)
    if p >= 6:
        sign = 5 if p == 8 else p - 2
        neg = torch.stack((codes >> sign, codes >> (sign + 1)), dim=-1) & 1
        z = torch.where(neg.bool(), -z, z)
    return z.flatten(-2)


def trial(x: Tensor, signs: Tensor, p: int, key: bool, variant: str) -> tuple[Tensor, Tensor]:
    use_rotation = variant in (
        "rotation",
        "folded",
        "rot_scale",
        "rot_scale_re",
        "rot_lsq",
        "rot_knorm",
    )
    angles = torch.arange(x.size(-1) // 2, device=x.device) * 2.39996323 if use_rotation else None
    pre_rotated = variant == "folded" and not key
    y = x.float() if pre_rotated else rotate(x.float(), signs, angles)
    mu = _pairwise_mean_16_torch(y)
    step = (mu.abs().amax(-1, keepdim=True) / 7).half().float()
    mu = (mu * step.clamp_min(1e-7).reciprocal()).round().clamp(-7, 7) * step
    r = y - mu.unsqueeze(1)
    scale = _seal_rms(r).half().float()
    normalized = r * scale.clamp_min(1e-7).reciprocal()
    z, codes = encode(normalized, p, approx=variant == "cand4")
    miss = extra = x.new_zeros((), dtype=torch.float32)
    if variant == "cand4":
        exact, ref = encode(normalized, p)
        miss = (codes != ref).float().mean()
        extra = (normalized - z).square().mean() - (normalized - exact).square().mean()
    if variant in ("scale", "rot_scale", "rot_scale_re"):
        scale = role_scale(r, z, key=key)
        if variant == "rot_scale_re" and not key:
            # 1-step HayateQuant Value reassignment under the updated role scale.
            z, codes = encode(r * scale.clamp_min(1e-7).reciprocal(), p)
            scale = role_scale(r, z, key=False)
    elif variant == "rot_lsq":
        scale = role_scale(r, z, key=False)
    elif variant == "rot_knorm":
        scale = total_norm_scale(y, mu.unsqueeze(1), r, z) if key else role_scale(r, z, key=False)
    recovered = mu.unsqueeze(1) + scale * z
    if not pre_rotated:
        recovered = rotate(recovered, signs, angles, inverse=True)
    norm = (recovered.norm(dim=-1) - x.float().norm(dim=-1)).abs().mean()
    return recovered.to(x.dtype), torch.stack((norm, miss, extra))


class GroupedRecords:
    """Isolated NHD fixture with one rectangular slab per (group, role).

    Remapping occurs only at construction. Each logical block has the same index in
    every slab. The prefix root includes the entire layer assignment and actual signs.
    """

    def __init__(
        self, groups: LayerGroups, signs: Tensor, seed: int, heads: int, capacity: int
    ) -> None:
        d = signs.numel()
        if signs.ndim != 1 or d not in (64, 128, 192, 256) or min(heads, capacity) < 1:
            raise ValueError("invalid grouped geometry")
        self.signs = signs.detach().float().clone()
        self.dim = d
        self.heads = heads
        self.groups = groups
        self.books = {p: _table(p, signs.device) for pair in groups.groups() for p in pair}
        self.records: dict[tuple[int, int], Tensor] = {}
        self.slabs: dict[tuple[tuple[int, int], int], Tensor] = {}
        for pair, layers in groups.groups().items():
            for role, p in enumerate(pair):
                width = groups.stride(p, d, 1)
                slab = torch.zeros(
                    (len(layers), capacity, heads, width), dtype=torch.uint8, device=signs.device
                )
                self.slabs[pair, role] = slab
                for row, layer in enumerate(layers):
                    self.records[layer, role] = slab[row]
        signs_id = hashlib.sha256(self.signs.cpu().numpy().tobytes()).hexdigest()
        self.codec = f"{groups.identity(seed, 'NHD', (), False, False)}/{heads}/{d}/{signs_id}"

    def prefix(self, model_id: str) -> ChainRoot:
        return ChainRoot(model_id, "bf16", self.codec, 16)

    def write(self, layer: int, role: int, ids: Tensor, x: Tensor) -> None:
        """Store complete blocks. Physical IDs are unique and supplied by the fixture."""
        p = self.groups.pairs[layer][role]
        y = rotate(x.float(), self.signs, None)
        mu = _pairwise_mean_16_torch(y)
        step = (mu.abs().amax(-1, keepdim=True) / 7).half()
        q = (mu * step.float().clamp_min(1e-7).reciprocal()).round().clamp(-7, 7)
        r = y - (q * step.float()).unsqueeze(1)
        scale = _seal_rms(r).half()
        _, codes = encode(r * scale.float().clamp_min(1e-7).reciprocal(), p, book=self.books[p])
        values = pack(codes.transpose(1, 2).contiguous(), p).flatten(2)
        scales = scale.transpose(1, 2).contiguous().flatten(2).view(torch.uint8)
        mean = pack((q + 8).byte(), 4)
        payload = torch.cat((values, scales, mean, step.contiguous().view(torch.uint8)), dim=-1)
        self.records[layer, role][ids, :, : payload.size(-1)] = payload

    def read(self, layer: int, role: int, ids: Tensor) -> Tensor:
        p = self.groups.pairs[layer][role]
        data = self.records[layer, role][ids]
        a = self.dim * p
        b = a + 32
        c = b + self.dim // 2
        codes = unpack(data[..., :a].reshape(-1, self.heads, 16, a // 16), p)
        values = _decode(codes, p, self.books[p])
        scale = data[..., a:b].contiguous().view(torch.float16).float().unsqueeze(-1)
        step = data[..., c : c + 2].contiguous().view(torch.float16).float()
        mu = (unpack(data[..., b:c], 4).float() - 8) * step
        x = rotate(mu.unsqueeze(2) + scale * values, self.signs, None, inverse=True)
        return x.transpose(1, 2).contiguous().bfloat16()
