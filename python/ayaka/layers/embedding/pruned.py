"""An index of the output head that finds the greedy token without reading the whole head.

A decode step of one greedy request reads every row of ``lm_head`` and keeps one. For 248,320 rows
of 2,048 BF16 weights that is 1 GB. :class:`PrunedHead` holds a 4-bit copy next to the head. The
copy gives each row an estimate of its logit and a bound on the error, and only the rows that could
still win are read in full.

For a row ``w``, the mean row ``mu`` and the orthonormal directions ``P``::

    w = mu + coords @ P + residual,     residual ~ step * (codes - 7.5)

Centring and the directions matter: the bound is ``|residual - step * (codes - 7.5)| * |q|``, where
``q`` is the part of the hidden state outside ``P``, and without them many more rows of a real head
stay above the best logit. Any ``P`` gives the right token; a good one leaves fewer rows to read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch import nn

from ayaka.core.errors import BackendError

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["PrunedHead"]

#: Directions kept in FP16 beside the codes.
_RANK: Final = 64
#: Elements of the head that are unpacked to float32 at a time while the index is built.
_CHUNK_ELEMENTS: Final = 2**22
#: Steps tried for each row, as multiples of the root mean square of its residual.
_STEPS: Final = (0.28, 0.30, 0.32, 0.34, 0.37, 0.41)
#: Covers the rounding of the float32 sums of the kernel, relative to the norms that are multiplied.
_SUM_SLACK: Final = 2.0**-12
#: Covers the rounding of the norms computed here.
_NORM_SLACK: Final = 1.0 + 2.0**-10


class PrunedHead(nn.Module):
    """The greedy token of one BF16 hidden state, equal to the argmax of the dense logits.

    Equal means what ``SamplingOps.argmax`` returns for ``head @ hidden`` in BF16: the logits are
    summed in float32 and rounded to BF16, and the smallest id wins a tie.

    Args:
        weight: ``[vocab, hidden]`` BF16 weight of the head on a CUDA device. Kept, not copied.

    Raises:
        ValueError: If :meth:`supports` refuses the weight.
        BackendError: If the native kernels do not have the pruned head.
    """

    codes: torch.Tensor
    coords: torch.Tensor
    rows: torch.Tensor
    basis: torch.Tensor
    mean: torch.Tensor
    work: torch.Tensor
    state: torch.Tensor

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        if not (self.supports(weight) and weight.is_cuda and weight.is_contiguous()):
            raise ValueError(
                "a pruned head needs a contiguous BF16 weight on a CUDA device, with a width of at "
                f"least {_RANK} that is a multiple of 32; "
                f"got {weight.dtype} {list(weight.shape)} on {weight.device}"
            )
        from ayaka.ops.backends.cuda import kernels

        if not kernels.has_pruned_head():
            raise BackendError("the native CUDA kernels were built without the pruned head")
        # In a tuple, so that the module tree does not list the parameter a second time.
        self._head = (weight,)
        vocab, dim = int(weight.shape[0]), int(weight.shape[1])
        with torch.inference_mode(False), torch.no_grad():
            mean = _mean_row(weight)
            basis = _directions(weight, mean, _RANK)
            tables = {
                "codes": torch.empty((vocab, dim // 2), dtype=torch.uint8, device=weight.device),
                "coords": torch.empty((vocab, _RANK), dtype=torch.float16, device=weight.device),
                "rows": torch.zeros((vocab, 4), dtype=torch.float32, device=weight.device),
                "basis": basis,
                "mean": mean,
                "work": torch.zeros(
                    kernels.pruned_head_work_floats(vocab, dim, _RANK), device=weight.device
                ),
                "state": torch.zeros(
                    kernels.PRUNED_HEAD_STATE_BYTES // 4, dtype=torch.int32, device=weight.device
                ),
            }
            for name, table in tables.items():
                self.register_buffer(name, table, persistent=False)
            for start, chunk in _chunks(weight):
                self._index(start, chunk)

    @staticmethod
    def supports(weight: torch.Tensor) -> bool:
        """Whether a weight of this dtype and shape can be indexed, wherever it is now."""
        return (
            weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and weight.shape[0] > 0
            and weight.shape[1] >= _RANK
            and weight.shape[1] % 32 == 0
        )

    @staticmethod
    def index_bytes(vocab_size: int, hidden_size: int) -> int:
        """Device bytes of the index of a head: a little more than a quarter of the BF16 head."""
        of_row = hidden_size // 2 + 2 * _RANK + 16  # codes, coordinates and the three numbers
        scratch = 4 * (hidden_size + _RANK + vocab_size + 2 * (vocab_size // 8 + 1)) + 64
        return vocab_size * of_row + 4 * hidden_size * (_RANK + 1) + scratch

    @property
    def rows_read(self) -> int:
        """Rows the last :meth:`argmax` read in full. Waits for the device."""
        return int(self.state[5].item())

    def _index(self, start: int, chunk: torch.Tensor) -> None:
        """Fill the tables of the rows from ``start`` on; ``chunk`` is theirs in float32."""
        end = start + chunk.shape[0]
        centred = chunk - self.mean
        directions = self.basis.transpose(0, 1)
        coords = (centred @ directions).to(torch.float16)
        residual = centred - coords.float() @ self.basis
        scale = residual.square().mean(1, keepdim=True).sqrt().clamp_min(1e-30)
        best = torch.full_like(scale, torch.inf)
        step = torch.zeros_like(scale)
        codes = torch.zeros_like(residual, dtype=torch.uint8)
        for multiple in _STEPS:
            candidate = (residual / (scale * multiple) + 8.0).floor_().clamp_(0.0, 15.0)
            levels = candidate - 7.5
            fitted = (residual * levels).sum(1, keepdim=True) / levels.square().sum(1, keepdim=True)
            error = _norms(residual - fitted * levels)
            better = error < best
            best = torch.where(better, error, best)
            step = torch.where(better, fitted, step)
            codes = torch.where(better, candidate.to(torch.uint8), codes)
        self.codes[start:end] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        self.coords[start:end] = coords
        rows = self.rows[start:end]
        rows[:, 0] = 16.0 * step[:, 0]
        rows[:, 1] = _NORM_SLACK * best[:, 0]
        # The residual is almost outside the directions; what is left inside counts here.
        rows[:, 2] = _NORM_SLACK * _norms(residual @ directions)[:, 0]
        rows[:, 2] += _SUM_SLACK * (_norms(chunk) + _norms(self.mean))[:, 0]

    def argmax(self, hidden: torch.Tensor, out: torch.Tensor) -> None:
        """Write the greedy token of ``hidden`` (``[1, hidden]`` BF16) to ``out`` (``[1]`` int64).

        It launches kernels only and never waits, so it can be captured in a CUDA graph. The index
        has one set of scratch buffers: two calls must not run at the same time.
        """
        from ayaka.ops.backends.cuda import kernels

        kernels.pruned_head_argmax(
            hidden,
            self._head[0],
            codes=self.codes,
            coords=self.coords,
            rows=self.rows,
            basis=self.basis,
            mean=self.mean,
            work=self.work,
            state=self.state,
            out=out,
        )


def _chunks(weight: torch.Tensor) -> Iterator[tuple[int, torch.Tensor]]:
    """The rows of ``weight`` in float32, a few thousand at a time, with the first row's number."""
    count = max(1, _CHUNK_ELEMENTS // int(weight.shape[1]))
    for start in range(0, int(weight.shape[0]), count):
        yield start, weight[start : start + count].float()


def _norms(rows: torch.Tensor) -> torch.Tensor:
    """The Euclidean norm of each row, as a column."""
    return rows.square().sum(-1, keepdim=True).sqrt()


def _mean_row(weight: torch.Tensor) -> torch.Tensor:
    total = torch.zeros(weight.shape[1], dtype=torch.float64, device=weight.device)
    for _, chunk in _chunks(weight):
        total += chunk.sum(0, dtype=torch.float64)
    return (total / weight.shape[0]).float()


def _directions(weight: torch.Tensor, mean: torch.Tensor, rank: int) -> torch.Tensor:
    """``[rank, hidden]``: the directions the centred rows vary most in, by power iteration."""
    dim = int(weight.shape[1])
    spread = torch.zeros((dim, dim), dtype=torch.float32, device=weight.device)
    for _, chunk in _chunks(weight):
        centred = chunk - mean
        spread += centred.transpose(0, 1) @ centred
    linalg: Any = torch.linalg
    generator = torch.Generator(device=weight.device).manual_seed(0)
    width = min(dim, rank + 32)
    guess = torch.randn((dim, width), generator=generator, device=weight.device)
    for _ in range(12):
        guess = cast("torch.Tensor", linalg.qr(spread @ guess).Q)
    small = guess.transpose(0, 1) @ spread @ guess
    vectors = cast("torch.Tensor", linalg.eigh(small).eigenvectors)[:, -rank:]
    return (guess @ vectors).transpose(0, 1).contiguous()
