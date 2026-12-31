"""CUDA sampling with a caller-supplied uniform and canonical token order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ayaka.core.errors import BackendError
from ayaka.ops.backends.torch import sampling as reference

if TYPE_CHECKING:
    import ctypes

__all__ = ["CudaSamplingOps"]


def _check_device(first: torch.Tensor, *others: torch.Tensor) -> None:
    if any(t.device != first.device for t in others):
        raise BackendError("sampling tensors must share a device")


class CudaSamplingOps:
    """Use the existing transforms and stable sort, then fuse filtering and the CDF draw."""

    apply_token_bitmask = staticmethod(reference.apply_token_bitmask)
    apply_logit_bias = staticmethod(reference.apply_logit_bias)
    apply_penalties = staticmethod(reference.apply_penalties)
    log_softmax = staticmethod(reference.log_softmax)

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib

    @staticmethod
    def argmax(logits: torch.Tensor, out: torch.Tensor) -> None:
        _check_device(logits, out)
        with torch.cuda.device(logits.device if logits.is_cuda else None):
            reference.argmax(logits, out)

    def uniform(
        self,
        seeds: torch.Tensor,
        positions: torch.Tensor,
        sequences: torch.Tensor,
        out: torch.Tensor,
        *,
        stream: int,
    ) -> None:
        _check_device(out, seeds, positions, sequences)
        if not out.is_cuda or not 0 < out.numel() < 2**31:
            reference.uniform(seeds, positions, sequences, out, stream=stream)
            return
        with torch.cuda.device(out.device):
            word = reference.check_uniform(seeds, positions, sequences, out, stream=stream)
            inputs = [t.contiguous() for t in (seeds, positions, sequences)]
            target = (
                out
                if out.is_contiguous()
                else torch.empty_like(out, memory_format=torch.contiguous_format)
            )
            rc = self._lib.ayaka_sampling_uniform(
                *(t.data_ptr() for t in inputs),
                target.data_ptr(),
                out.numel(),
                sequences.element_size(),
                word,
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise BackendError(f"ayaka_sampling_uniform failed with status {rc}")
            if target is not out:
                out.copy_(target)

    def sample(
        self,
        logits: torch.Tensor,
        temperature: torch.Tensor,
        top_k: torch.Tensor,
        top_p: torch.Tensor,
        min_p: torch.Tensor,
        u: torch.Tensor,
        out: torch.Tensor,
        *,
        kept_logprobs: torch.Tensor | None = None,
    ) -> None:
        params = (temperature, top_k, top_p, min_p, u)
        _check_device(logits, *params, out)
        if kept_logprobs is not None:
            _check_device(logits, kept_logprobs)
        # Grid.y and the per-row prefix scan are bounded. Select by shape only,
        # never by the filter values staged at graph capture.
        if (
            not logits.is_cuda
            or logits.ndim != 2
            or not 0 < logits.shape[0] <= 65535
            or not 0 < logits.shape[1] <= 262144
        ):
            reference.sample(logits, *params, out, kept_logprobs=kept_logprobs)
            return
        with torch.cuda.device(logits.device):
            values, ids = reference.ordered_logits(
                logits, *params, out, kept_logprobs=kept_logprobs
            )
            rows, vocab = logits.shape
            tiles = (vocab + 1023) // 1024
            work = torch.empty((rows, tiles + 2), dtype=torch.float64, device=logits.device)
            inputs = [t.contiguous() for t in (values, ids, *params)]
            target = (
                out
                if out.is_contiguous()
                else torch.empty(rows, device=out.device, dtype=out.dtype)
            )
            logs = kept_logprobs
            if logs is not None and not logs.is_contiguous():
                logs = torch.empty_like(logs, memory_format=torch.contiguous_format)
            rc = self._lib.ayaka_fused_sample(
                *(t.data_ptr() for t in inputs),
                target.data_ptr(),
                logs.data_ptr() if logs is not None else None,
                work.data_ptr(),
                rows,
                vocab,
                torch.cuda.current_stream().cuda_stream,
            )
            if rc:
                raise BackendError(f"ayaka_fused_sample failed with status {rc}")
            if target is not out:
                out.copy_(target)
            if kept_logprobs is not None and logs is not None and logs is not kept_logprobs:
                kept_logprobs.copy_(logs)
