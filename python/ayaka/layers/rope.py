"""The rotary position embedding and its scalings.

:class:`RotaryEmbedding` owns the fp32 cosine/sine table of
:mod:`ayaka.ops.rope` and rotates the queries and keys of a step with it. The
table is computed from the inverse frequencies, which is where the scalings
differ. With ``dim = rotary_dim`` and ``i`` in ``[0, dim / 2)``::

    default   inv_freq[i] = theta ** (-2i / dim)
    linear    inv_freq[i] / factor
    llama3    per band of wavelength 2*pi / inv_freq[i], against the trained context L:
                  wavelength < L / high_freq_factor     unchanged
                  wavelength > L / low_freq_factor      inv_freq[i] / factor
                  otherwise                             a linear blend of the two, by
                      s = (L / wavelength - low_freq_factor) / (high_freq_factor - low_freq_factor)
    yarn      a blend of the interpolated (inv_freq / factor) and the original frequencies
              over the bands between the corrections of beta_fast and beta_slow rotations,
              and cos and sin multiplied by attention_factor (0.1 * ln(factor) + 1 by default)

These are the formulas of Hugging Face's ``modeling_rope_utils`` for the same
names; ``tests/layers`` checks the frequencies against independent copies of
them and, with ``transformers`` installed, against the library itself.

The table takes ``4 * rotary_dim`` bytes for every position, 512 MiB for a context of one million
and 128 rotated channels. After :meth:`RotaryEmbedding.drop_table` there is none, and a step
computes the rows of its own positions. They hold the same bits.

The table is a buffer, not a parameter: no checkpoint stores it. A model built
on the meta device has no table until :meth:`RotaryEmbedding.reset_cache` runs,
which ``CausalLM.initialize_buffers`` does after the loader has given the model
its memory.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from ayaka.configs.model import RopeScaling
    from ayaka.ops.backend import OpsBackend

__all__ = ["RotaryEmbedding", "rope_inverse_frequencies"]

type _KnownRows = dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
"""By embedding and positions: the positions, their rows and the index of each."""


def rope_inverse_frequencies(
    rotary_dim: int, theta: float, scaling: RopeScaling | None
) -> tuple[list[float], float]:
    """The ``rotary_dim / 2`` inverse frequencies and the attention factor of a rotary embedding.

    Pure Python on floats, so the table it leads to is the same on every device.

    Raises:
        ValueError: If ``rotary_dim`` is not even and positive.
    """
    if rotary_dim < 2 or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be even and positive, got {rotary_dim}")
    half = rotary_dim // 2
    base = [theta ** -(2 * i / rotary_dim) for i in range(half)]
    if scaling is None:
        return base, 1.0
    factor = scaling.factor
    match scaling.kind:
        case "linear":
            return [freq / factor for freq in base], 1.0
        case "llama3":
            return _llama3(base, scaling), 1.0
        case "yarn":
            return _yarn(rotary_dim, theta, scaling)
        case "proportional":
            return _proportional(rotary_dim, theta, scaling), 1.0


def _proportional(rotary_dim: int, theta: float, scaling: RopeScaling) -> list[float]:
    half = rotary_dim // 2
    angles = int(scaling.partial_rotary_factor * rotary_dim // 2)
    freqs = [(theta ** -(2 * i / rotary_dim)) / scaling.factor for i in range(angles)]
    if angles < half:
        freqs.extend([0.0] * (half - angles))
    return freqs


def _trained_context(scaling: RopeScaling) -> int:
    trained = scaling.original_max_position_embeddings
    if trained is None:  # RopeScaling refuses this for llama3 and yarn
        raise ValueError(f"{scaling.kind} scaling needs original_max_position_embeddings")
    return trained


def _llama3(base: list[float], scaling: RopeScaling) -> list[float]:
    trained = _trained_context(scaling)
    low_wavelength = trained / scaling.low_freq_factor
    high_wavelength = trained / scaling.high_freq_factor
    scaled: list[float] = []
    for freq in base:
        wavelength = 2 * math.pi / freq
        if wavelength < high_wavelength:
            scaled.append(freq)
        elif wavelength > low_wavelength:
            scaled.append(freq / scaling.factor)
        else:
            smooth = (trained / wavelength - scaling.low_freq_factor) / (
                scaling.high_freq_factor - scaling.low_freq_factor
            )
            scaled.append((1 - smooth) * freq / scaling.factor + smooth * freq)
    return scaled


def _yarn_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _yarn(rotary_dim: int, theta: float, scaling: RopeScaling) -> tuple[list[float], float]:
    trained = _trained_context(scaling)
    factor = scaling.factor
    attention_factor = scaling.attention_factor
    if attention_factor is None:
        if scaling.mscale and scaling.mscale_all_dim:
            attention_factor = _yarn_mscale(factor, scaling.mscale) / _yarn_mscale(
                factor, scaling.mscale_all_dim
            )
        else:
            attention_factor = _yarn_mscale(factor)

    def correction(rotations: float) -> float:
        # The dimension whose wavelength fits ``rotations`` times into the trained context.
        return (rotary_dim * math.log(trained / (rotations * 2 * math.pi))) / (2 * math.log(theta))

    raw_low = correction(scaling.beta_fast)
    raw_high = correction(scaling.beta_slow)
    low_val = math.floor(raw_low) if scaling.truncate else raw_low
    high_val = math.ceil(raw_high) if scaling.truncate else raw_high
    low = max(low_val, 0)
    high = min(high_val, rotary_dim - 1)
    high_f = high + 0.001 if low == high else float(high)
    half = rotary_dim // 2
    frequencies: list[float] = []
    for i in range(half):
        position_freq = theta ** (2 * i / rotary_dim)
        extrapolated = 1.0 / position_freq
        interpolated = 1.0 / (factor * position_freq)
        ramp = min(max((i - low) / (high_f - low), 0.0), 1.0)
        keep = 1.0 - ramp  # the share of the original frequency
        frequencies.append(interpolated * (1 - keep) + extrapolated * keep)
    return frequencies, attention_factor


class RotaryEmbedding(nn.Module):
    """Rotates queries and keys by their positions; shared by every attention layer of a model.

    Args:
        rotary_dim: Elements of a head that are rotated; even, at most the head width.
        max_positions: Rows of the table: positions ``0`` to ``max_positions - 1``.
        theta: Base of the frequencies (``rope_theta``).
        scaling: The context-extension scaling, or ``None``.
        interleaved: Pair elements ``2i, 2i + 1`` (GPT-J style) instead of ``i, i + half``.
        ops: The backend whose ``rope`` ops build the table and rotate.
        device: Where the table lives; ``"meta"`` leaves it unallocated.

    Raises:
        ValueError: If ``rotary_dim`` is not even and positive, or ``max_positions`` is not
            positive.
    """

    cache: torch.Tensor
    _inv_freq_cache: torch.Tensor | None

    def __init__(
        self,
        rotary_dim: int,
        *,
        max_positions: int,
        theta: float,
        scaling: RopeScaling | None = None,
        interleaved: bool = False,
        ops: OpsBackend,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if max_positions < 1:
            raise ValueError(f"max_positions must be positive, got {max_positions}")
        inv_freq, attention_factor = rope_inverse_frequencies(rotary_dim, theta, scaling)
        self.rotary_dim = rotary_dim
        self.max_positions = max_positions
        self.interleaved = interleaved
        self.attention_factor = attention_factor
        self._inv_freq = inv_freq
        self._ops = ops.rope
        self.has_table = True
        self.register_buffer(
            "cache",
            torch.empty(max_positions, rotary_dim, dtype=torch.float32, device=device),
            persistent=False,
        )
        self._inv_freq_cache = None
        if self.cache.device.type != "meta":
            self.reset_cache()

    def reset_cache(self) -> None:
        """Compute the table into the buffer, on whatever device it now lives."""
        inv_freq = torch.tensor(self._inv_freq, dtype=torch.float32, device=self.cache.device)
        self._inv_freq_cache = inv_freq
        if self.has_table:
            self._ops.build_cache(inv_freq, self.cache, attention_factor=self.attention_factor)

    def drop_table(self) -> None:
        """Do without the table from now on; before the loader gives the model its memory."""
        self.has_table = False
        self.cache = self.cache.new_empty((0, self.rotary_dim))

    def rows(
        self, positions: torch.Tensor, known_rows: _KnownRows | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A table that holds ``positions``, and the index of each of them in it.

        That is the whole table and ``positions`` themselves, or, without a table, one row for
        each. ``known_rows``, from :meth:`~ayaka.layers.context.RotaryRows.for_layer`,
        keeps these for the layers after
        this one.
        """
        if self.has_table:
            return self.cache, positions
        key = (id(self), id(positions))
        known = None if known_rows is None else known_rows.get(key)
        if known is None:
            inv_freq = self._inverse_frequencies(positions.device)
            count = positions.shape[0]
            rows = torch.empty(
                (count, self.rotary_dim), dtype=torch.float32, device=positions.device
            )
            self._ops.build_rows(positions, inv_freq, rows, attention_factor=self.attention_factor)
            indices = torch.arange(count, dtype=torch.int32, device=positions.device)
            known = (positions, rows, indices)  # the positions too, so that no other has their id
            if known_rows is not None:
                known_rows[key] = known
        return known[1], known[2]

    def _inverse_frequencies(self, device: torch.device) -> torch.Tensor:
        inv_freq = self._inv_freq_cache
        if inv_freq is None or inv_freq.device != device:
            inv_freq = torch.tensor(self._inv_freq, dtype=torch.float32, device=device)
            self._inv_freq_cache = inv_freq
        return inv_freq

    def forward(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        known_rows: _KnownRows | None = None,
    ) -> None:
        """Rotate ``q`` ``[N, heads, head_dim]`` and ``k`` ``[N, kv_heads, head_dim]`` in place.

        ``positions`` is the ``[N]`` position of each row; every one must be below
        ``max_positions`` (the op does not check, a check would read the device). ``known_rows``
        is for :meth:`rows`.
        """
        table, indices = self.rows(positions, known_rows)
        self._ops.apply(indices, q, k, table, interleaved=self.interleaved)

    def rotate_tensor(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Return a rotated copy of a single ``[N, heads, head_dim]`` tensor without mutating it.

        Used by Dual Chunk Attention to materialize ``q_intra``, ``q_succ``, ``q_inter`` and
        modulo-wrapped keys independently.
        """
        out = x.clone().contiguous()
        dummy = torch.empty((x.shape[0], 1, x.shape[2]), dtype=x.dtype, device=x.device)
        table, indices = self.rows(positions)
        self._ops.apply(indices, out, dummy, table, interleaved=self.interleaved)
        return out

    def apply_mrope(
        self,
        positions_3d: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        section: tuple[int, ...],
        *,
        interleaved: bool = True,
    ) -> None:
        """Apply 3D multimodal RoPE (T, H, W axes) in place to ``q`` and ``k``."""
        half = self.rotary_dim // 2
        inv = self._inverse_frequencies(q.device)
        angles = positions_3d[..., None].float() * inv
        cos_all = angles.cos() * self.attention_factor
        sin_all = angles.sin() * self.attention_factor
        sec = section if len(section) >= 3 else (half, 0, 0)
        if interleaved:
            cos_mix = cos_all[0].clone()
            sin_mix = sin_all[0].clone()
            for axis, offset in ((1, 1), (2, 2)):
                limit = min(sec[axis] * 3, half)
                cos_mix[:, offset:limit:3] = cos_all[axis, :, offset:limit:3]
                sin_mix[:, offset:limit:3] = sin_all[axis, :, offset:limit:3]
        else:
            s0 = min(sec[0], half)
            s1 = min(sec[1], max(0, half - s0))
            s2 = max(0, half - s0 - s1)
            cos_mix = torch.cat(
                (
                    cos_all[0, :, :s0],
                    cos_all[1, :, s0 : s0 + s1],
                    cos_all[2, :, s0 + s1 : s0 + s1 + s2],
                ),
                dim=-1,
            )
            sin_mix = torch.cat(
                (
                    sin_all[0, :, :s0],
                    sin_all[1, :, s0 : s0 + s1],
                    sin_all[2, :, s0 + s1 : s0 + s1 + s2],
                ),
                dim=-1,
            )
        cos_u = cos_mix[:, None, :]
        sin_u = sin_mix[:, None, :]
        for x in (q, k):
            part = x[..., : self.rotary_dim]
            wide = part.float()
            first = wide[..., :half]
            second = wide[..., half:]
            rotated = torch.cat(
                (first * cos_u - second * sin_u, second * cos_u + first * sin_u), dim=-1
            )
            part.copy_(rotated)
