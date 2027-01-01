"""The sampler: logits and a :class:`~ayaka.sampling.batch.SamplingBatch` in, tokens out.

The order of the steps is :mod:`ayaka.ops.sampling`'s (temperature, top-k, top-p, min-p,
then the inverse CDF of one random number per row). The random number is a pure function
of the row's seed and position, so a row gets the same token whatever else is in the step:
the batch size, the order of the rows and the other requests do not matter, and a
speculative window verifies each position with the number plain decoding would have used.

Masks, logit bias, penalties and logprobs are steps before and after this one, in the order
:mod:`ayaka.ops.sampling` fixes; :meth:`Sampler.sample` runs them when the step's
:class:`~ayaka.sampling.logits.LogitControls` ask for them, on a float32 copy of the logits, and
keeps the short path (one ``argmax`` or one ``sample``) for a step that asks for none.

This module imports torch. Import it through ``ayaka.sampling``, which loads it on first use.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from ayaka.ops.sampling import DrawStream
from ayaka.sampling.logprobs import token_logprobs

if TYPE_CHECKING:
    from ayaka.core.outputs import TokenLogprob
    from ayaka.ops.sampling import SamplingOps
    from ayaka.sampling.batch import SamplingBatch
    from ayaka.sampling.logits import LogitControls

__all__ = ["Sampler"]

# Limit each float32 sort temporary to 64 MiB (or one vocabulary row). The reference
# sampler keeps multiple such tensors and an int64 sort order live at once.
_MAX_DRAW_ELEMENTS = 16 * 1024 * 1024


class Sampler:
    """Picks one token per row of a step.

    Args:
        ops: The sampling family of the backend chosen for this engine
            (``OpsBackend.sampling``).
    """

    def __init__(self, ops: SamplingOps) -> None:
        self._ops = ops

    def sample(
        self,
        logits: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        controls: LogitControls | None = None,
    ) -> list[TokenLogprob | None]:
        """Write the token id of every row into ``out``.

        Args:
            logits: ``[rows, vocab]`` in a compute dtype, on the batch's device.
            batch: The step's parameters, with one entry per row of ``logits``.
            out: ``[rows]`` int64, allocated by the caller. Padding rows of the batch get a
                token too; the caller ignores it.
            controls: Masks, bias, penalties and logprobs of the rows, or ``None``.

        Returns:
            Per row, the logprobs it asked for, or ``None``; empty without ``controls``.

        Raises:
            ValueError: If the batch and the logits disagree on the number of rows.
            BackendError: If the backend cannot run the call, for example on logits it
                refuses (NaN, or a row with no finite value).
        """
        if logits.ndim != 2 or logits.shape[0] != batch.size:
            raise ValueError(
                f"logits must be [{batch.size}, vocab] to match the batch, got {list(logits.shape)}"
            )
        needs_chunk = controls is not None or not bool(
            getattr(self._ops, "streams_without_sort", False)
        )
        if (
            needs_chunk
            and logits.numel() > _MAX_DRAW_ELEMENTS
            and batch.size > 1
            and out.shape == (batch.size,)
        ):
            return self._sample_chunks(logits, batch, out, controls)
        if controls is None:
            self._draw(logits, batch, out)
            return []
        ops = self._ops
        # float() aliases fp32 model logits. A replay or a verification pass may reuse them.
        x = logits.to(torch.float32, copy=True)
        if controls.bitmask is not None:
            ops.apply_token_bitmask(x, controls.bitmask)
        if controls.bias is not None:
            ops.apply_logit_bias(x, *controls.bias)
        raw: torch.Tensor | None = None
        if controls.any_raw_logprobs:
            raw = torch.empty_like(x)
            ops.log_softmax(x, raw)
        if controls.penalties is not None:
            ops.apply_penalties(x, *controls.penalties)
        drawn: torch.Tensor | None = None
        if controls.any_sampling_logprobs:
            drawn = torch.empty_like(x)
        self._draw(x, batch, out, drawn)
        return token_logprobs(controls.logprobs, out, raw=raw, drawn=drawn)

    def _sample_chunks(
        self,
        logits: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        controls: LogitControls | None,
    ) -> list[TokenLogprob | None]:
        """Draw independent rows in order, bounding the sort and logprob workspace."""
        width = max(1, _MAX_DRAW_ELEMENTS // logits.shape[1])
        if controls is not None and controls.bias is not None:
            # Sparse bias indices name rows of the complete batch. Apply them once
            # before slicing, without reading device indices back to the host.
            logits = logits.to(torch.float32, copy=True)
            if controls.bitmask is not None:
                self._ops.apply_token_bitmask(logits, controls.bitmask)
            self._ops.apply_logit_bias(logits, *controls.bias)
            controls = replace(controls, bitmask=None, bias=None)
        result: list[TokenLogprob | None] = []
        for start in range(0, batch.size, width):
            rows = slice(start, start + width)
            part = replace(
                batch,
                seeds=batch.seeds[rows],
                positions=batch.positions[rows],
                sequences=batch.sequences[rows],
                temperature=batch.temperature[rows],
                top_k=batch.top_k[rows],
                top_p=batch.top_p[rows],
                min_p=batch.min_p[rows],
            )
            subset = None
            if controls is not None:
                penalties = None
                if controls.penalties is not None:
                    seen, counts, repetition, frequency, presence = controls.penalties
                    penalties = (
                        seen[rows],
                        counts[rows],
                        repetition[rows],
                        frequency[rows],
                        presence[rows],
                    )
                subset = replace(
                    controls,
                    bitmask=controls.bitmask[rows] if controls.bitmask is not None else None,
                    penalties=penalties,
                    logprobs=controls.logprobs[rows],
                )
            result.extend(self.sample(logits[rows], part, out[rows], subset))
        return result

    def _draw(
        self,
        logits: torch.Tensor,
        batch: SamplingBatch,
        out: torch.Tensor,
        drawn: torch.Tensor | None = None,
    ) -> None:
        """Temperature, filters and the draw; ``drawn`` gets the distribution's logprobs."""
        if batch.all_greedy and drawn is None:
            self._ops.argmax(logits, out)
            return
        u = torch.empty(batch.size, dtype=torch.float32, device=batch.device)
        self._ops.uniform(batch.seeds, batch.positions, batch.sequences, u, stream=DrawStream.PICK)
        self._ops.sample(
            logits,
            batch.temperature,
            batch.top_k,
            batch.top_p,
            batch.min_p,
            u,
            out,
            kept_logprobs=drawn,
        )
